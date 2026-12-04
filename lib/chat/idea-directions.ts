export type IdeaDirection = { title: string; instruction: string };

export const IDEA_DIRECTIONS_SPEC =
  'Offer exactly three ways to build on the same idea. Vary who it helps, how it works, or what it produces. ' +
  'Name what each option creates with a short title in everyday words, like “One-page flyer” or “Sign-up sheet”. ' +
  'Use the instruction for one short sentence that tells the agent what to create. ' +
  'Return three JSON objects in an array, each with a title (up to 70 characters) and instruction (up to 300 characters). ' +
  'Tie every option to the user’s idea.';

export function ideaDirectionsPrompt(id: string) {
  const marker = `\n\n[[CHATOTL_DIRECTIONS_${id}]]\n`;
  return {
    marker,
    prompt: 'For requests to brainstorm, design, or develop an idea, answer the request normally, then append ' +
      'three optional creation directions using the exact marker below followed by the JSON array. ' +
      'Use the marker once and put nothing after the JSON. Only include the block when choices would help. ' +
      'The requested output takes priority over these optional directions. Omit the block when the user asks for a strict format, ' +
      'only the requested answer, or no suggestions. ' + IDEA_DIRECTIONS_SPEC + marker,
  };
}

export function readIdeaDirections(value: unknown): IdeaDirection[] {
  if (!Array.isArray(value) || value.length !== 3) return [];
  const directions: IdeaDirection[] = [];
  for (const item of value) {
    const candidate = item as Partial<IdeaDirection> | null;
    if (!candidate || typeof candidate.title !== 'string' || typeof candidate.instruction !== 'string') return [];
    const title = candidate.title.trim().replace(/\s+/g, ' ');
    const instruction = candidate.instruction.trim().replace(/\s+/g, ' ');
    if (!title || title.length > 70 || !instruction || instruction.length > 300) return [];
    directions.push({ title, instruction });
  }
  const unique = (field: keyof IdeaDirection) => new Set(directions.map((item) => item[field].toLowerCase())).size === 3;
  return unique('title') && unique('instruction') ? directions : [];
}

export function ideaDirectionsFromMetadata(value: unknown): IdeaDirection[] {
  if (!value || typeof value !== 'object') return [];
  return readIdeaDirections((value as { idea_directions?: unknown }).idea_directions);
}

export function createDirectionPrompt({ title, instruction }: IdeaDirection) {
  return `Create the “${title}” version. ${instruction}`;
}

export function splitIdeaDirections(marker: string | null) {
  if (marker === null) {
    return {
      push: (chunk: string) => chunk,
      finish: () => ({ tail: '', directions: [] }),
    };
  }

  let pending = '';
  let footer: string | null = null;

  return {
    push(chunk: string) {
      if (footer !== null) {
        footer += chunk;
        return '';
      }

      const text = pending + chunk;
      const start = text.indexOf(marker);
      if (start !== -1) {
        pending = '';
        footer = text.slice(start + marker.length);
        return text.slice(0, start);
      }

      let keep = Math.min(text.length, marker.length - 1);
      while (keep > 0 && !marker.startsWith(text.slice(-keep))) keep--;
      pending = text.slice(text.length - keep);
      return text.slice(0, text.length - keep);
    },
    finish() {
      let directions: IdeaDirection[] = [];
      if (footer !== null) {
        try {
          const wrapped = footer.trim().match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
          directions = readIdeaDirections(JSON.parse(wrapped?.[1] ?? footer));
        } catch {
          // Keep the reply even if the provider supplied a malformed directions block.
        }
      }
      return { tail: pending, directions };
    },
  };
}
