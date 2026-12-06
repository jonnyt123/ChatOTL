export type ProjectFile = { path: string; content: string };
export type RequiredFileCheck = { path: string; status: 'present' | 'missing' | 'empty' };

export const MAX_PROJECT_FILES = 24;
export const MAX_FILE_BYTES = 24_000;
export const MAX_TOTAL_BYTES = 60_000;
const encoder = new TextEncoder();

/** Capacity is measured in UTF-8 bytes, not JS characters or ZIP size. */
export function projectFileCapacity(files: readonly ProjectFile[]) {
  const bytesUsed = files.reduce((total, file) => total + encoder.encode(file.content).byteLength, 0);
  return {
    filesUsed: files.length,
    bytesUsed,
    maxFiles: MAX_PROJECT_FILES,
    maxFileBytes: MAX_FILE_BYTES,
    maxTotalBytes: MAX_TOTAL_BYTES,
    remainingFiles: Math.max(0, MAX_PROJECT_FILES - files.length),
    remainingBytes: Math.max(0, MAX_TOTAL_BYTES - bytesUsed),
  };
}

function projectPath(value: unknown): string {
  if (typeof value !== 'string' || value.length > 160) throw new Error('Invalid project file path.');
  const components = value.split('/');
  if (components.some((part) => !/^[A-Za-z0-9._-]{1,64}$/.test(part) || part.endsWith('.') ||
      part.toLowerCase() === '.git' || /^\.(?:env)(?:\.|$)/i.test(part) && !/^\.env\.example$/i.test(part) ||
      /^(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)/i.test(part))) {
    throw new Error('Invalid project file path.');
  }
  return value;
}

export function readRequiredProjectFiles(value: unknown): string[] {
  if (!Array.isArray(value) || value.length > MAX_PROJECT_FILES) throw new Error('Invalid required file list.');
  const paths = value.map(projectPath);
  if (new Set(paths.map((path) => path.toLowerCase())).size !== paths.length) {
    throw new Error('Duplicate required file paths.');
  }
  return paths;
}

export function checkRequiredProjectFiles(paths: string[], files: ProjectFile[]): RequiredFileCheck[] {
  const byPath = new Map(files.map(({ path, content }) => [path, content]));
  return paths.map((path) => {
    const content = byPath.get(path);
    if (content === undefined) return { path, status: 'missing' };
    return { path, status: content.trim() ? 'present' : 'empty' };
  });
}

function fileList(value: unknown): ProjectFile[] {
  if (value === undefined) return [];
  if (!Array.isArray(value) || value.length > MAX_PROJECT_FILES) throw new Error('Invalid project file list.');
  const paths = new Set<string>();
  return value.map((entry: unknown) => {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) throw new Error('Invalid project file.');
    const { path: rawPath, content } = entry as Record<string, unknown>;
    const path = projectPath(rawPath);
    if (paths.has(path.toLowerCase()) || typeof content !== 'string' || content.includes('\0') ||
        encoder.encode(content).byteLength > MAX_FILE_BYTES) throw new Error('Invalid project file content.');
    paths.add(path.toLowerCase());
    return { path, content };
  });
}

export function mergeProjectFiles(previous: unknown, changed?: unknown, removed?: unknown): ProjectFile[] {
  const files = new Map(fileList(previous).map((file) => [file.path, file]));
  const updates = fileList(changed);
  if (removed !== undefined && (!Array.isArray(removed) || removed.length > MAX_PROJECT_FILES)) {
    throw new Error('Invalid project file removal list.');
  }
  const removedPaths = new Set<string>();
  for (const entry of removed ?? []) {
    const path = projectPath(entry);
    const canonical = path.toLowerCase();
    if (removedPaths.has(canonical) || updates.some((file) => file.path.toLowerCase() === canonical)) {
      throw new Error('Conflicting project file changes.');
    }
    removedPaths.add(canonical);
    // A case-only mismatch is ambiguous on portable filesystems. Reject it
    // rather than silently failing to remove an existing file.
    if (!files.has(path) && [...files.keys()].some((existing) => existing.toLowerCase() === canonical)) {
      throw new Error('Conflicting project file changes.');
    }
    files.delete(path);
  }
  for (const file of updates) files.set(file.path, file);

  const snapshot = [...files.values()].sort((first, second) => first.path.localeCompare(second.path, 'en'));
  const paths = new Set(snapshot.map(({ path }) => path.toLowerCase()));
  if (paths.size !== snapshot.length || snapshot.length > MAX_PROJECT_FILES ||
      projectFileCapacity(snapshot).bytesUsed > MAX_TOTAL_BYTES) {
    throw new Error('Project files exceed the workspace archive limits.');
  }
  for (const path of paths) {
    const components = path.split('/');
    for (let index = 1; index < components.length; index += 1) {
      if (paths.has(components.slice(0, index).join('/'))) throw new Error('Conflicting project file paths.');
    }
  }
  return snapshot;
}

export const MAX_SAVED_PROJECT_VERSIONS = 24;

/** Edit only an existing exact path; old snapshots remain untouched. */
export function editProjectFile(previous: ProjectFile[], path: string, content: string): ProjectFile[] {
  const existing = previous.find(file => file.path === path);
  if (!existing) throw new Error('The selected file is not in this saved version.');
  if (existing.content === content) throw new Error('No changes to save.');
  return mergeProjectFiles(previous, [{ path, content }]);
}
