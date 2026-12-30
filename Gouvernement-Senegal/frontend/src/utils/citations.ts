/** Retourne les numéros de sources cités dans une réponse (ex. « [1] »). */
export function extractCitations(text: string): number[] {
  const found = new Set<number>();
  const regex = /\[(\d+)\]/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(text)) !== null) {
    found.add(Number(match[1]));
  }
  return [...found].sort((a, b) => a - b);
}
