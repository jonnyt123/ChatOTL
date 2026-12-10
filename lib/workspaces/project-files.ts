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

export type ProjectFileOperation =
  | { action: 'edit' | 'create'; path: string; content: string }
  | { action: 'delete'; path: string }
  | { action: 'rename'; path: string; newPath: string }
  | { action: 'import'; files: ProjectFile[] };
export type ProjectRevisionOperation = ProjectFileOperation | { action: 'restore'; restoreStep: number };

export function readProjectRevisionOperation(value: unknown): ProjectRevisionOperation {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid revision.');
  const input = value as Record<string, unknown>;
  const action = input.action === undefined ? 'edit' : input.action;
  if (action === 'restore') {
    if (typeof input.restoreStep !== 'number' || !Number.isSafeInteger(input.restoreStep) || input.restoreStep < 1) throw new Error('Invalid restore version.');
    return { action, restoreStep: input.restoreStep };
  }
  if (action === 'import') {
    const files = fileList(input.files);
    if (!files.length) throw new Error('Select at least one file.');
    return { action, files };
  }
  const path = projectPath(input.path);
  if (action === 'edit' || action === 'create') {
    if (typeof input.content !== 'string') throw new Error('Invalid file content.');
    return { action, path, content: input.content };
  }
  if (action === 'delete') return { action, path };
  if (action === 'rename') return { action, path, newPath: projectPath(input.newPath) };
  throw new Error('Invalid revision action.');
}

export function applyProjectFileOperation(previous: ProjectFile[], operation: ProjectFileOperation): ProjectFile[] {
  const snapshot = mergeProjectFiles(previous);
  if (operation.action === 'import') {
    const incoming = fileList(operation.files);
    if (!incoming.length) throw new Error('Select at least one file.');
    const existing = new Set(snapshot.map(file => file.path.toLowerCase()));
    if (incoming.some(file => existing.has(file.path.toLowerCase()))) throw new Error('An imported file already exists.');
    return mergeProjectFiles(snapshot, incoming);
  }
  if (operation.action === 'edit') return editProjectFile(snapshot, operation.path, operation.content);
  if (operation.action === 'create') {
    if (snapshot.some(file => file.path.toLowerCase() === operation.path.toLowerCase())) throw new Error('File already exists.');
    return mergeProjectFiles(snapshot, [{ path: operation.path, content: operation.content }]);
  }
  const existing = snapshot.find(file => file.path === operation.path);
  if (!existing) throw new Error('File not found.');
  if (operation.action === 'delete') return mergeProjectFiles(snapshot, [], [existing.path]);
  if (operation.action !== 'rename' || operation.newPath === existing.path) throw new Error('Invalid rename.');
  if (snapshot.some(file => file.path !== existing.path && file.path.toLowerCase() === operation.newPath.toLowerCase())) throw new Error('Destination already exists.');
  return mergeProjectFiles(snapshot.filter(file => file.path !== existing.path), [{ path: operation.newPath, content: existing.content }]);
}

/** Plan a copy or restoration using the existing create operation and archive limits. */
export function planProjectFileCopy(current: ProjectFile[], source: ProjectFile, destination: string): ProjectFileOperation {
  const operation: ProjectFileOperation = { action: 'create', path: destination.trim(), content: source.content };
  applyProjectFileOperation(current, operation);
  return operation;
}

/** Export only explicitly selected, validated saved paths. Never include removed files or substitute a case-insensitive match. */
export function selectProjectFiles(current: ProjectFile[], paths: string[]): ProjectFile[] {
  if (!Array.isArray(paths) || paths.length === 0 || paths.length > MAX_PROJECT_FILES ||
      new Set(paths).size !== paths.length) throw new Error('Select one or more distinct saved files.');
  const snapshot = mergeProjectFiles(current);
  const byPath = new Map(snapshot.map(file => [file.path, file]));
  return paths.map(path => {
    const file = byPath.get(projectPath(path));
    if (!file) throw new Error('A selected file is no longer in this saved version.');
    return file;
  }).sort((first, second) => first.path.localeCompare(second.path, 'en'));
}
