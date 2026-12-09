import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';
import { chunkText } from '@/lib/files/chunk-text';
import { persistRegistration } from '@/lib/files/registration-lifecycle';
import { reconcileRegistration } from '@/lib/files/registration-recovery';
import { extensionOf, makeUploadPath, parseUploadRegistration, validateUploadFile } from '@/lib/files/upload-contract';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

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
  let recovering = false;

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
      .select('id,name,mime_type,size_bytes,status,created_at,storage_path')
      .eq('id', id)
      .eq('user_id', user.id)
      .maybeSingle();
    if (existingError) return NextResponse.json({ error: 'Could not check the upload.' }, { status: 500 });
    if (existing) {
      if (existing.storage_path !== storagePath || existing.name !== name || existing.size_bytes !== sizeBytes) {
        return NextResponse.json({ error: 'Upload registration does not match the existing document.' }, { status: 409 });
      }
      if (existing.mime_type.toLowerCase() !== mimeType.toLowerCase()) {
        return NextResponse.json({ error: 'Upload content type does not match the existing document.' }, { status: 409 });
      }
      if (existing.status === 'ready') {
        const document: DocumentRow = {
          id: existing.id, name: existing.name, mime_type: existing.mime_type,
          size_bytes: existing.size_bytes, status: existing.status, created_at: existing.created_at,
        };
        return NextResponse.json({ document });
      }
      if (existing.status !== 'processing' && existing.status !== 'failed') {
        return NextResponse.json({ error: 'File cannot be recovered in its current state.' }, { status: 409 });
      }
      recovering = true;
    }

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

  if (recovering) {
    const result = await reconcileRegistration<DocumentRow>(chunks, {
      async insertMissing() {
        const { error } = await supabase.from('document_chunks').upsert(chunks.map((content, chunkIndex) => ({
          document_id: id, user_id: user.id, chunk_index: chunkIndex, content,
        })), { onConflict: 'document_id,chunk_index', ignoreDuplicates: true });
        return error ? { ok: false, status: 500, error: 'Could not recover missing file index entries.' } : { ok: true };
      },
      async readChunks() {
        const { data, error } = await supabase.from('document_chunks').select('chunk_index,content')
          .eq('document_id', id).eq('user_id', user.id).limit(chunks.length + 1);
        return error ? null : data;
      },
      async attach() {
        if (!conversationId) return { ok: true };
        const { error } = await supabase.from('conversation_documents').upsert({
          conversation_id: conversationId, document_id: id, user_id: user.id,
        }, { onConflict: 'conversation_id,document_id', ignoreDuplicates: true });
        return error ? { ok: false, status: 400, error: 'Could not attach the recovered document.' } : { ok: true };
      },
      async publish() {
        const { data: updated, error } = await supabase.from('documents').update({ status: 'ready' })
          .eq('id', id).eq('user_id', user.id).eq('storage_path', storagePath)
          .in('status', ['processing', 'failed']).select('id,name,mime_type,size_bytes,status,created_at').maybeSingle();
        if (error) return { ok: false, status: 500, error: 'Could not confirm file recovery.' };
        if (updated) return { ok: true, document: updated };
        // A concurrent successful publication is also a successful recovery.
        const { data: ready, error: lookupError } = await supabase.from('documents')
          .select('id,name,mime_type,size_bytes,status,created_at').eq('id', id).eq('user_id', user.id)
          .eq('storage_path', storagePath).eq('status', 'ready').maybeSingle();
        if (lookupError || !ready) return { ok: false, status: 409, error: 'File changed during recovery. Refresh saved files.' };
        return { ok: true, document: ready };
      },
    });
    if (!result.ok) return NextResponse.json({ error: result.error }, { status: result.status });
    return NextResponse.json({ document: result.document });
  }

  const result = await persistRegistration<DocumentRow>({
    async claim() {
      const { error } = await supabase.from('documents').insert({
        id, user_id: user.id, name: candidate.name, mime_type: mimeType,
        storage_path: storagePath, size_bytes: candidate.size, status: 'processing',
      });
      if (error?.code === '23505') return { ok: false, status: 409, error: 'File registration already exists. Refresh saved files before retrying.' };
      if (error) return { ok: false, status: 500, error: 'Could not confirm file metadata.' };
      return { ok: true };
    },
    async index() {
      const { error } = await supabase.from('document_chunks').insert(chunks.map((content, chunkIndex) => ({
        document_id: id, user_id: user.id, chunk_index: chunkIndex, content,
      })));
      return error ? { ok: false, status: 500, error: 'Could not index the uploaded file.' } : { ok: true };
    },
    async attach() {
      if (!conversationId) return { ok: true };
      const { error } = await supabase.from('conversation_documents').upsert({
        conversation_id: conversationId, document_id: id, user_id: user.id,
      });
      return error ? { ok: false, status: 400, error: 'Could not attach the uploaded document to the conversation.' } : { ok: true };
    },
    async publish() {
      const { data: document, error } = await supabase.from('documents')
        .update({ status: 'ready' }).eq('id', id).eq('user_id', user.id).eq('status', 'processing')
        .select('id,name,mime_type,size_bytes,status,created_at').single();
      if (error || !document) return { ok: false, status: 500, error: 'Could not confirm file registration. Refresh saved files before retrying.' };
      return { ok: true, document };
    },
    async markFailed() {
      await supabase.from('documents').update({ status: 'failed' }).eq('id', id).eq('user_id', user.id).eq('status', 'processing');
    },
  });

  // No registration failure can establish that a shared Storage object is safe
  // to delete. Keep it until an explicit user deletion or verified reconciliation.
  if (!result.ok) return NextResponse.json({ error: result.error }, { status: result.status });
  return NextResponse.json({ document: result.document }, { status: 201 });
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
