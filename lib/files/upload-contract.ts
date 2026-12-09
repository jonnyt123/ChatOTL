export const MAX_FILE_BYTES = 15 * 1024 * 1024;

const SUPPORTED_EXTENSIONS = new Set([
  'pdf', 'txt', 'md', 'markdown', 'csv', 'json', 'js', 'jsx', 'ts', 'tsx',
  'css', 'html', 'xml', 'yaml', 'yml', 'py', 'java', 'c', 'cpp', 'h', 'hpp', 'sql',
]);

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export type UploadRegistration = {
  id: string;
  name: string;
  mimeType: string;
  sizeBytes: number;
  storagePath: string;
  conversationId: string | null;
};

export function extensionOf(name: string): string {
  const index = name.lastIndexOf('.');
  return index >= 0 ? name.slice(index + 1).toLowerCase() : '';
}

export function safeFileName(name: string): string {
  return name.replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 180) || 'upload';
}

export function makeUploadPath(userId: string, documentId: string, name: string): string {
  return `${userId}/${documentId}/${safeFileName(name)}`;
}

export function validateUploadFile(name: string, sizeBytes: number): string | null {
  if (!name || name.length > 255 || /[/\\\x00-\x1f\x7f]/.test(name)) {
    return 'Choose a file with a valid name (255 characters or fewer).';
  }
  if (!Number.isSafeInteger(sizeBytes) || sizeBytes <= 0 || sizeBytes > MAX_FILE_BYTES) {
    return 'Files must be between 1 byte and 15 MB.';
  }
  if (!SUPPORTED_EXTENSIONS.has(extensionOf(name))) {
    return 'Unsupported file type. Upload PDF, text, Markdown, CSV, JSON, or source-code files.';
  }
  return null;
}

export function parseUploadRegistration(
  input: unknown,
  authenticatedUserId: string,
): { value: UploadRegistration; error: null } | { value: null; error: string } {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return { value: null, error: 'Invalid upload registration.' };
  }
  const record = input as Record<string, unknown>;
  const { id, name, mimeType, sizeBytes, storagePath, conversationId } = record;
  if (typeof id !== 'string' || !UUID_V4.test(id)) {
    return { value: null, error: 'Invalid document ID.' };
  }
  if (typeof name !== 'string' || typeof sizeBytes !== 'number') {
    return { value: null, error: 'Invalid file metadata.' };
  }
  const fileError = validateUploadFile(name, sizeBytes);
  if (fileError) return { value: null, error: fileError };
  if (typeof storagePath !== 'string' || storagePath !== makeUploadPath(authenticatedUserId, id, name)) {
    return { value: null, error: 'File path does not belong to the signed-in user.' };
  }
  if (mimeType !== undefined && (typeof mimeType !== 'string' || mimeType.length > 160 || /[\x00-\x1f\x7f]/.test(mimeType))) {
    return { value: null, error: 'Invalid file content type.' };
  }
  if (conversationId != null && (typeof conversationId !== 'string' || !UUID_V4.test(conversationId))) {
    return { value: null, error: 'Invalid conversation ID.' };
  }
  return {
    value: {
      id,
      name,
      mimeType: typeof mimeType === 'string' && mimeType ? mimeType : 'application/octet-stream',
      sizeBytes,
      storagePath,
      conversationId: typeof conversationId === 'string' ? conversationId : null,
    },
    error: null,
  };
}
