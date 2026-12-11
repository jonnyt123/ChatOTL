/** Match the current server limits before persisting or sending a message. */
export function composerCharacterLimit(mode: string): number {
  return mode === 'team' || mode === 'image' ? 4_000 : 200_000;
}
export function composerLengthState(input: string, mode: string) {
  const count = input.trim().length;
  const limit = composerCharacterLimit(mode);
  return { count, limit, over: count > limit, near: count >= Math.floor(limit * .9) };
}
