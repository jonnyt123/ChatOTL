/** Display a pricing link only when the API explicitly reports a plan limit. */
export function isUpgradeRequired(status: number, data: unknown): boolean {
  if (status !== 402 && status !== 429) return false;
  if (!data || typeof data !== 'object' || Array.isArray(data)) return false;
  return (data as { upgradeRequired?: unknown }).upgradeRequired === true;
}

/** Keep unexpected backend details private while explaining transport failures. */
export function chatErrorText(error: unknown): string {
  if (error instanceof TypeError && /failed to fetch|networkerror|network request failed/i.test(error.message)) {
    return 'Connection interrupted. Please check your connection and retry.';
  }
  if (error instanceof Error) return error.message;
  return 'Could not send your message. Please try again.';
}
