export type RegistrationResult<T> =
  | { ok: true; document: T }
  | { ok: false; status: 400 | 409 | 500; error: string };

type Failure = Extract<RegistrationResult<never>, { ok: false }>;
type Operation = { ok: true } | Failure;

/** Only a request that obtained the unique processing row may publish it. */
export async function persistRegistration<T>(ops: {
  claim: () => Promise<Operation>;
  index: () => Promise<Operation>;
  attach: () => Promise<Operation>;
  publish: () => Promise<RegistrationResult<T>>;
  markFailed: () => Promise<unknown>;
}): Promise<RegistrationResult<T>> {
  const unknown: Failure = { ok: false, status: 500, error: 'Could not confirm file registration. Refresh saved files before retrying.' };
  let claimed = false;
  let publishing = false;
  try {
    const claim = await ops.claim();
    if (!claim.ok) return claim;
    claimed = true;
    for (const operation of [ops.index, ops.attach]) {
      const result = await operation();
      if (!result.ok) {
        await ops.markFailed().catch(() => undefined);
        return result;
      }
    }
    publishing = true;
    return await ops.publish();
  } catch {
    if (claimed && !publishing) await ops.markFailed().catch(() => undefined);
    return unknown;
  }
}

/** Once registration was dispatched, a missing response cannot prove it failed. */
export function canDiscardUpload(registrationStarted: boolean): boolean {
  return !registrationStarted;
}

/** Never treat an in-progress or failed row as a registered attachment. */
export function isReadyDocument(document: { status: string }): boolean {
  return document.status === 'ready';
}
