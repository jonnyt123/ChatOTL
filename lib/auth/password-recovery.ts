type AuthError = { message?: string } | null;
type RecoveryAuthClient = {
  resetPasswordForEmail: (
    email: string,
    options: { redirectTo: string },
  ) => Promise<{ error: AuthError }>;
  updateUser: (attributes: { password: string }) => Promise<{ error: AuthError }>;
};

export type RecoveryActionResult =
  | { ok: true }
  | { ok: false; error: string };

function errorMessage(error: unknown, fallback: string) {
  if (error && typeof error === 'object' && 'message' in error &&
      typeof error.message === 'string' && error.message.trim()) {
    return error.message;
  }
  return fallback;
}

/** Request a recovery link without leaking an unhandled rejection into the form. */
export async function requestPasswordRecovery(
  auth: Pick<RecoveryAuthClient, 'resetPasswordForEmail'>,
  email: string,
  origin: string,
): Promise<RecoveryActionResult> {
  const normalizedEmail = email.trim();
  if (!normalizedEmail) {
    return { ok: false, error: 'Enter the email address attached to your ChatOTL account.' };
  }

  let redirectTo: string;
  try {
    const applicationOrigin = new URL(origin);
    if (applicationOrigin.protocol !== 'https:' && applicationOrigin.protocol !== 'http:') {
      return { ok: false, error: 'Could not request a password-reset link. Check your connection and try again.' };
    }
    const callback = new URL('/auth/callback', applicationOrigin.origin);
    callback.searchParams.set('next', '/auth/reset-password');
    redirectTo = callback.toString();
  } catch {
    return { ok: false, error: 'Could not request a password-reset link. Check your connection and try again.' };
  }

  try {
    const { error } = await auth.resetPasswordForEmail(normalizedEmail, { redirectTo });
    return error
      ? { ok: false, error: errorMessage(error, 'Could not request a password-reset link.') }
      : { ok: true };
  } catch (error) {
    return { ok: false, error: errorMessage(error, 'Could not request a password-reset link. Check your connection and try again.') };
  }
}

/** Convert both Supabase errors and transport failures into recoverable form state. */
export async function saveRecoveredPassword(
  auth: Pick<RecoveryAuthClient, 'updateUser'>,
  password: string,
): Promise<RecoveryActionResult> {
  try {
    const { error } = await auth.updateUser({ password });
    return error
      ? { ok: false, error: errorMessage(error, 'Could not update your password.') }
      : { ok: true };
  } catch (error) {
    return { ok: false, error: errorMessage(error, 'Could not update your password. Check your connection and try again.') };
  }
}
