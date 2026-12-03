import { NextResponse } from 'next/server';
import { getPluginAvailability } from '@/lib/chat/plugin-availability';
import { createAdminClient } from '@/lib/supabase/admin';
import { createClient } from '@/lib/supabase/server';

export const runtime = 'nodejs';
export const maxDuration = 90;

const TERMINAL_FAILURES = new Set(['Error', 'Failed', 'Request Moderated', 'Content Moderated']);

type BflSubmission = {
  id?: string;
  polling_url?: string;
};

type BflResult = {
  status?: string;
  result?: {
    sample?: string;
  };
};

function validDimension(value: unknown, fallback: number) {
  if (typeof value !== 'number' || !Number.isInteger(value)) return fallback;
  if (value < 64 || value > 2048 || value % 16 !== 0) return fallback;
  return value;
}

async function sleep(milliseconds: number) {
  await new Promise((resolve) => setTimeout(resolve, milliseconds));
}

export async function GET(request: Request) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  const conversationId = new URL(request.url).searchParams.get('conversationId');
  if (!conversationId) {
    return NextResponse.json({ error: 'Conversation ID is required.' }, { status: 400 });
  }

  const { data, error } = await supabase
    .from('image_generations')
    .select('id,assistant_message_id,original_prompt,storage_path,width,height,status,created_at')
    .eq('conversation_id', conversationId)
    .eq('status', 'ready')
    .order('created_at', { ascending: true });

  if (error) return NextResponse.json({ error: error.message }, { status: 500 });

  const images = await Promise.all(
    (data ?? []).map(async (row) => {
      if (!row.storage_path) return { ...row, url: null };
      const { data: signed } = await supabase.storage
        .from('generated-images')
        .createSignedUrl(row.storage_path, 60 * 60);
      return { ...row, url: signed?.signedUrl ?? null };
    }),
  );

  return NextResponse.json({ images });
}

export async function POST(request: Request) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  if (!getPluginAvailability().imageGeneration) {
    return NextResponse.json({ error: 'Image generation is currently unavailable.' }, { status: 503 });
  }

  let generationId: string | null = null;

  try {
    const body = await request.json();
    const conversationId = typeof body.conversationId === 'string' ? body.conversationId : '';
    const userMessageId = typeof body.userMessageId === 'string' ? body.userMessageId : null;
    const prompt = typeof body.prompt === 'string' ? body.prompt.trim() : '';
    const width = validDimension(body.width, 1024);
    const height = validDimension(body.height, 1024);

    if (!conversationId) {
      return NextResponse.json({ error: 'Conversation ID is required.' }, { status: 400 });
    }
    if (!prompt || prompt.length > 4_000) {
      return NextResponse.json({ error: 'Image prompt must be between 1 and 4,000 characters.' }, { status: 400 });
    }
    if (width * height > 2048 * 2048) {
      return NextResponse.json({ error: 'Image dimensions cannot exceed 4 megapixels.' }, { status: 400 });
    }

    const { data: conversation, error: conversationError } = await supabase
      .from('conversations')
      .select('id')
      .eq('id', conversationId)
      .single();

    if (conversationError || !conversation) {
      return NextResponse.json({ error: 'Conversation not found.' }, { status: 404 });
    }

    const { data: subscription } = await supabase
      .from('subscriptions')
      .select('plan,status')
      .eq('user_id', user.id)
      .maybeSingle();

    const paid =
      (subscription?.plan === 'pro' || subscription?.plan === 'unlimited') &&
      (subscription?.status === 'active' || subscription?.status === 'trialing');

    if (!paid) {
      return NextResponse.json(
        { error: 'Image generation is available on Pro and Unlimited plans.', upgradeRequired: true },
        { status: 402 },
      );
    }

    const apiKey = process.env.BFL_API_KEY;
    if (!apiKey) throw new Error('Missing BFL_API_KEY.');

    const model = process.env.BFL_IMAGE_MODEL ?? 'flux-2-pro';
    generationId = crypto.randomUUID();

    const { error: pendingError } = await supabase.from('image_generations').insert({
      id: generationId,
      user_id: user.id,
      conversation_id: conversationId,
      user_message_id: userMessageId,
      status: 'pending',
      original_prompt: prompt,
      generation_prompt: prompt,
      provider: 'bfl',
      model,
      width,
      height,
    });
    if (pendingError) throw pendingError;

    const submissionResponse = await fetch(`https://api.bfl.ai/v1/${model}`, {
      method: 'POST',
      headers: {
        accept: 'application/json',
        'Content-Type': 'application/json',
        'x-key': apiKey,
      },
      body: JSON.stringify({ prompt, width, height }),
    });

    const submission = (await submissionResponse.json().catch(() => null)) as BflSubmission | null;
    if (!submissionResponse.ok || !submission?.polling_url) {
      throw new Error(`BFL submission failed (${submissionResponse.status}).`);
    }

    await supabase
      .from('image_generations')
      .update({
        status: 'processing',
        provider_request_id: submission.id ?? null,
        provider_polling_url: submission.polling_url,
        started_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      })
      .eq('id', generationId);

    let resultUrl: string | null = null;
    let terminalStatus = '';

    for (let attempt = 0; attempt < 75; attempt += 1) {
      const pollResponse = await fetch(submission.polling_url, {
        headers: { accept: 'application/json', 'x-key': apiKey },
        cache: 'no-store',
      });
      const result = (await pollResponse.json().catch(() => null)) as BflResult | null;
      terminalStatus = result?.status ?? '';

      if (terminalStatus === 'Ready' && result?.result?.sample) {
        resultUrl = result.result.sample;
        break;
      }
      if (TERMINAL_FAILURES.has(terminalStatus)) break;
      await sleep(800);
    }

    if (!resultUrl) {
      const moderated = terminalStatus.includes('Moderated');
      await supabase
        .from('image_generations')
        .update({
          status: moderated ? 'moderated' : 'failed',
          error_code: terminalStatus || 'timeout',
          completed_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        })
        .eq('id', generationId);

      return NextResponse.json(
        { error: moderated ? 'The image request was moderated.' : 'Image generation did not complete.' },
        { status: moderated ? 400 : 504 },
      );
    }

    const imageResponse = await fetch(resultUrl, { cache: 'no-store' });
    if (!imageResponse.ok) throw new Error('Could not download the generated image before its provider URL expired.');

    const imageBytes = new Uint8Array(await imageResponse.arrayBuffer());
    const mimeType = imageResponse.headers.get('content-type')?.split(';')[0] || 'image/jpeg';
    const extension = mimeType === 'image/png' ? 'png' : mimeType === 'image/webp' ? 'webp' : 'jpg';
    const storagePath = `${user.id}/${conversationId}/${generationId}.${extension}`;
    const admin = createAdminClient();

    const { error: uploadError } = await admin.storage
      .from('generated-images')
      .upload(storagePath, imageBytes, { contentType: mimeType, upsert: false });
    if (uploadError) throw uploadError;

    const { data: assistantMessage, error: messageError } = await supabase
      .from('messages')
      .insert({
        conversation_id: conversationId,
        user_id: user.id,
        role: 'assistant',
        content: `Generated image: ${prompt}`,
        model,
      })
      .select('id,role,content,created_at,model')
      .single();
    if (messageError || !assistantMessage) throw messageError ?? new Error('Could not save image message.');

    const { error: updateError } = await admin
      .from('image_generations')
      .update({
        assistant_message_id: assistantMessage.id,
        status: 'ready',
        storage_path: storagePath,
        output_mime_type: mimeType,
        completed_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      })
      .eq('id', generationId)
      .eq('user_id', user.id);
    if (updateError) throw updateError;

    await supabase
      .from('conversations')
      .update({ updated_at: new Date().toISOString() })
      .eq('id', conversationId);

    const { data: signed } = await admin.storage
      .from('generated-images')
      .createSignedUrl(storagePath, 60 * 60);

    return NextResponse.json({
      message: assistantMessage,
      image: {
        id: generationId,
        assistant_message_id: assistantMessage.id,
        original_prompt: prompt,
        width,
        height,
        url: signed?.signedUrl ?? null,
      },
    });
  } catch (error) {
    if (generationId) {
      try {
        const admin = createAdminClient();
        await admin
          .from('image_generations')
          .update({
            status: 'failed',
            error_code: error instanceof Error ? error.message.slice(0, 500) : 'unknown_error',
            completed_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
          })
          .eq('id', generationId);
      } catch {
        // Preserve the original failure if metadata cleanup also fails.
      }
    }

    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Image generation failed.' },
      { status: 500 },
    );
  }
}
