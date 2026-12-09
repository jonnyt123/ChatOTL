export type ReviewSource = { path: string; content: string };
export type ReviewChange = 'Added' | 'Updated' | 'Removed';
export type ReviewFilter = 'all' | 'changed' | 'Added' | 'Updated' | 'Removed' | 'unchanged';
export type ReviewFile = { path: string; content?: string; previous?: string; change?: ReviewChange };

export function reviewFiles(current: readonly ReviewSource[], previous?: readonly ReviewSource[]): ReviewFile[] {
  const baseline = new Map(previous?.map(({ path, content }) => [path, content]));
  const files = current.map<ReviewFile>((file) => {
    const before = baseline.get(file.path);
    baseline.delete(file.path);
    if (previous === undefined || file.content === before) return file;
    return { ...file, previous: before, change: before === undefined ? 'Added' : 'Updated' };
  });
  for (const [path, content] of baseline) files.push({ path, previous: content, change: 'Removed' });
  return files;
}

export function reviewCounts(files: readonly ReviewFile[]) {
  const counts = { Added: 0, Updated: 0, Removed: 0, unchanged: 0 };
  for (const file of files) counts[file.change ?? 'unchanged']++;
  return counts;
}

export function filterReviewFiles(files: readonly ReviewFile[], query: string, filter: ReviewFilter, hasBaseline: boolean) {
  const search = query.trim().toLowerCase();
  return files.filter(file => {
    if (!file.path.toLowerCase().includes(search)) return false;
    if (!hasBaseline || filter === 'all') return true;
    if (filter === 'changed') return file.change !== undefined;
    if (filter === 'unchanged') return file.change === undefined;
    return file.change === filter;
  });
}

export function reviewEmptyMessage(query: string, filter: ReviewFilter, hasBaseline: boolean) {
  if (hasBaseline && filter !== 'all') return 'No files match your filters.';
  if (query.trim()) return 'No files match your search.';
  return 'No project files in this step.';
}
