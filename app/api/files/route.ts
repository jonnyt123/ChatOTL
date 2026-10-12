import { NextResponse } from 'next/server';
import { createClient } from '@/lib/supabase/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const MAX_FILE_BYTES = 15 * 1024 * 1024;
const MAX_EXTRACTED_CHARACTERS = 750_000;
const SUPPORTED_EXTENSIONS = new Set([
  'pdf',
  'txt',
  'md',
  'markdown',
  'csv',
  'json',
  'js',
  'jsx',
  'ts',
  'tsx',
  'css',
  'html',
  'xml',
  'yaml',
  'yml',
  'py',
  'java',
  'c',
  'cpp',
  'h',
  'hpp',
  'sql',
]);

type DocumentRow = {
  id: string;
  name: string;
  mime_type: string;
  size_bytes: number;
  status: string;
  created_at: string;
};

function extensionOf(name: string) {
  const index = name.lastIndexOf('.');
  return index >= 0 ? name.slice(index + 1).toLowerCase() : '';
}

function safeFileName(name: string) {
  return name.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 180) || 'upload';
}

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

  const formData = await request.formData();
  const candidate = formData.get('file');
  const conversationId = formData.get('conversationId');

  if (!(candidate instanceof File)) {
    return NextResponse.json({ error: 'A file is required.' }, { status: 400 });
  }

  if (candidate.size <= 0 || candidate.size > MAX_FILE_BYTES) {
    return NextResponse.json({ error: 'Files must be between 1 byte and 15 MB.' }, { status: 400 });
  }

  const extension = extensionOf(candidate.name);
  if (!SUPPORTED_EXTENSIONS.has(extension)) {
    return NextResponse.json(
      { error: 'Unsupported file type. Upload PDF, text, Markdown, CSV, JSON, or source-code files.' },
      { status: 415 },
    );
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

  const id = crypto.randomUUID();
  const fileName = safeFileName(candidate.name);
  const storagePath = `${user.id}/${id}/${fileName}`;
  const mimeType = candidate.type || 'application/octet-stream';

  const { error: uploadError } = await supabase.storage
    .from('chatotl-files')
    .upload(storagePath, candidate, { contentType: mimeType, upsert: false });

  if (uploadError) {
    return NextResponse.json({ error: uploadError.message }, { status: 500 });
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

  if (typeof conversationId === 'string' && conversationId) {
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

  const { error: deleteError } = await supabase.from('documents').delete().eq('id', id);
  if (deleteError) return NextResponse.json({ error: deleteError.message }, { status: 500 });

  await supabase.storage.from('chatotl-files').remove([document.storage_path]);
  return NextResponse.json({ ok: true });
}
