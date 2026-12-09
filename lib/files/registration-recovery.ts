export type RecoveryResult<T> =
  | { ok: true; document: T }
  | { ok: false; status: 400 | 409 | 500; error: string };
type Failure = Extract<RecoveryResult<never>, { ok: false }>;
type Operation = { ok: true } | Failure;
export type IndexedChunk = { chunk_index: number; content: string };

/** Existing rows are immutable during recovery: missing chunks may be inserted,
 * but conflicting or extra chunks must never be replaced or published. */
export function matchesRegistrationChunks(expected: readonly string[], actual: readonly IndexedChunk[]): boolean {
  if (!expected.length || expected.length !== actual.length) return false;
  const seen = new Set<number>();
  for (const row of actual) {
    if (!Number.isInteger(row.chunk_index) || row.chunk_index < 0 || row.chunk_index >= expected.length ||
        seen.has(row.chunk_index) || row.content !== expected[row.chunk_index]) return false;
    seen.add(row.chunk_index);
  }
  return true;
}

/** No cleanup or status reset on failure. Concurrent recovery is additive and
 * publication is guarded by the caller's owner/id/status predicates. */
export async function reconcileRegistration<T>(expected: readonly string[], ops: {
  insertMissing: () => Promise<Operation>;
  readChunks: () => Promise<readonly IndexedChunk[] | null>;
  attach: () => Promise<Operation>;
  publish: () => Promise<RecoveryResult<T>>;
}): Promise<RecoveryResult<T>> {
  const failure: Failure = { ok: false, status: 500, error: 'Could not confirm file recovery. Retry the saved file.' };
  try {
    const inserted = await ops.insertMissing();
    if (!inserted.ok) return inserted;
    const rows = await ops.readChunks();
    if (!rows) return failure;
    if (!matchesRegistrationChunks(expected, rows)) {
      return { ok: false, status: 409, error: 'Stored file index differs from the recovered text. Existing data was preserved.' };
    }
    const attached = await ops.attach();
    if (!attached.ok) return attached;
    return await ops.publish();
  } catch {
    return failure;
  }
}
