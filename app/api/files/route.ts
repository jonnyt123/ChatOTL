import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';
import { extensionOf, makeUploadPath, parseUploadRegistration, validateUploadFile } from '@/lib/files/upload-contract';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const MAX_EXTRACTED_CHARACTERS = 750_000;

type DocumentRow = {
  id: string;
  name: string;
  mime_type: string;
  size_bytes: number;
  status: string;
  created_at: string;
};

async function extractFileText(file: File) {
  const extension = extensionOf(file.name);

  if (extension === 'pdf' || file.type === 'application/pdf') {
    const { extractText, getDocumentProxy } = await import('unpdf');
    const buffer = new Uint8Array(await file.arrayBuffer());
    const pdf = await getDocumentProxy(buffer);
    const result = await extractText(pdf, { mergePages: true });
    return result.text;
  }

  return file.text();
}

function chunkText(input: string) {
  const normalized = input.replace(/\r\n/g, '\n').replace(/\n{4,}/g, '\n\n\n').trim();
  const text = normalized.slice(0, MAX_EXTRACTED_CHARACTERS);
  const chunks: string[] = [];
  const chunkSize = 1_800;
  const overlap = 250;

  for (let start = 0; start < text.length && chunks.length < 300; start += chunkSize - overlap) {
    let end = Math.min(start + chunkSize, text.length);
    if (end < text.length) {
      const boundary = Math.max(
        text.lastIndexOf('\n', end),
        text.lastIndexOf('. ', end),
        text.lastIndexOf(' ', end),
      );
      if (boundary > start + 700) end = boundary + 1;
    }

    const chunk = text.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    if (end >= text.length) break;
  }

  return chunks;
}

export async function GET() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  const { data, error } = await supabase
    .from('documents')
    .select('id,name,mime_type,size_bytes,status,created_at')
    .order('created_at', { ascending: false })
    .limit(100);

  if (error) return NextResponse.json({ error: error.message }, { status: 500 });
  return NextResponse.json({ documents: (data ?? []) as DocumentRow[] });
}

export async function POST(request: Request) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  // New clients put binary data straight into private Supabase Storage.
  // Only the small registration payload reaches the Vercel Function.
  // The multipart branch remains temporarily for older open browser tabs.
  const direct = request.headers.get('content-type')?.includes('application/json') ?? false;
  let candidate: File;
  let id: string;
  let storagePath: string;
  let conversationId: string | null;

  if (direct) {
    const payload: unknown = await request.json().catch(() => null);
    const registration = parseUploadRegistration(payload, user.id);
    if (!registration.value) {
      return NextResponse.json({ error: registration.error }, { status: 400 });
    }

    ({ id, storagePath, conversationId } = registration.value);
    const { name, mimeType, sizeBytes } = registration.value;

    // Retry-safe: do not delete a previously processed upload on a repeat POST.
    const { data: existing, error: existingError } = await supabase
      .from('documents')
      .select('id,name,mime_type,size_bytes,status,created_at')
      .eq('id', id)
      .maybeSingle();
    if (existingError) return NextResponse.json({ error: 'Could not check the upload.' }, { status: 500 });
    if (existing) return NextResponse.json({ document: existing });

    const { data: stored, error: downloadError } = await supabase.storage
      .from('chatotl-files')
      .download(storagePath);
    if (downloadError || !stored) {
      return NextResponse.json({ error: 'Uploaded file not found in your private storage.' }, { status: 404 });
    }
    if (stored.size !== sizeBytes) {
      return NextResponse.json({ error: 'Uploaded file size does not match its metadata.' }, { status: 400 });
    }
    candidate = new File([stored], name, { type: mimeType });
  } else {
    let formData: FormData;
    try {
      formData = await request.formData();
    } catch {
      return NextResponse.json({ error: 'Invalid file upload.' }, { status: 400 });
    }
    const uploadedFile = formData.get('file');
    if (!(uploadedFile instanceof File)) {
      return NextResponse.json({ error: 'A file is required.' }, { status: 400 });
    }
    candidate = uploadedFile;
    id = crypto.randomUUID();
    storagePath = makeUploadPath(user.id, id, candidate.name);
    const requestedConversationId = formData.get('conversationId');
    conversationId = typeof requestedConversationId === 'string' && requestedConversationId
      ? requestedConversationId
      : null;
  }

  const validationError = validateUploadFile(candidate.name, candidate.size);
  if (validationError) {
    return NextResponse.json({ error: validationError }, { status: validationError.startsWith('Unsupported') ? 415 : 400 });
  }

  let extractedText: string;
  try {
    extractedText = await extractFileText(candidate);
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? `Could not read file: ${error.message}` : 'Could not read file.' },
      { status: 422 },
    );
  }

  const chunks = chunkText(extractedText);
  if (!chunks.length) {
    return NextResponse.json({ error: 'No readable text was found in this file.' }, { status: 422 });
  }

  const mimeType = candidate.type || 'application/octet-stream';
  if (!direct) {
    const { error: uploadError } = await supabase.storage
      .from('chatotl-files')
      .upload(storagePath, candidate, { contentType: mimeType, upsert: false });
    if (uploadError) {
      return NextResponse.json({ error: uploadError.message }, { status: 500 });
    }
  }

  const { data: document, error: documentError } = await supabase
    .from('documents')
    .insert({
      id,
      user_id: user.id,
      name: candidate.name,
      mime_type: mimeType,
      storage_path: storagePath,
      size_bytes: candidate.size,
      status: 'ready',
    })
    .select('id,name,mime_type,size_bytes,status,created_at')
    .single();

  if (documentError || !document) {
    await supabase.storage.from('chatotl-files').remove([storagePath]);
    return NextResponse.json({ error: documentError?.message ?? 'Could not save file metadata.' }, { status: 500 });
  }

  const rows = chunks.map((content, chunkIndex) => ({
    document_id: id,
    user_id: user.id,
    chunk_index: chunkIndex,
    content,
  }));

  const { error: chunksError } = await supabase.from('document_chunks').insert(rows);
  if (chunksError) {
    await supabase.from('documents').delete().eq('id', id);
    await supabase.storage.from('chatotl-files').remove([storagePath]);
    return NextResponse.json({ error: chunksError.message }, { status: 500 });
  }

  if (conversationId) {
    const { error: linkError } = await supabase.from('conversation_documents').upsert({
      conversation_id: conversationId,
      document_id: id,
      user_id: user.id,
    });
    if (linkError) {
      await supabase.from('documents').delete().eq('id', id).eq('user_id', user.id);
      await supabase.storage.from('chatotl-files').remove([storagePath]);
      return NextResponse.json({ error: 'Could not attach the uploaded document to the conversation.' }, { status: 400 });
    }
  }

  return NextResponse.json({ document }, { status: 201 });
}

export async function DELETE(request: Request) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (!user) return NextResponse.json({ error: 'Unauthorized.' }, { status: 401 });

  const id = new URL(request.url).searchParams.get('id');
  if (!id) return NextResponse.json({ error: 'Document ID is required.' }, { status: 400 });

  const { data: document, error: lookupError } = await supabase
    .from('documents')
    .select('id,storage_path')
    .eq('id', id)
    .single();

  if (lookupError || !document) {
    return NextResponse.json({ error: 'Document not found.' }, { status: 404 });
  }

  // Remove the private object first. Do not report account-data deletion while
  // the underlying binary could still exist in Storage.
  const { error: storageError } = await supabase.storage
    .from('chatotl-files')
    .remove([document.storage_path]);
  if (storageError) {
    console.error('[ChatOTL] File Storage cleanup failed:', storageError);
    return NextResponse.json({ error: 'Could not delete the stored file. Please retry.' }, { status: 502 });
  }

  // Foreign keys cascade to document_chunks and conversation_documents.
  const { error: deleteError } = await supabase.from('documents').delete().eq('id', id);
  if (deleteError) return NextResponse.json({ error: deleteError.message }, { status: 500 });
  return NextResponse.json({ ok: true });
}
