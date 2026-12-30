import type { ReadyInfo, Source } from './types';

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '');

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export interface SseEvent {
  event: string;
  data: Record<string, unknown>;
}

/** Analyse un bloc SSE (« event: ...\ndata: ...\n\n »). */
export function parseSseBlock(block: string): SseEvent | null {
  let event = 'message';
  const dataLines: string[] = [];
  for (const rawLine of block.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    if (line.startsWith('event:')) event = line.slice(6).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
  }
  if (!dataLines.length) return null;
  try {
    return { event, data: JSON.parse(dataLines.join('\n')) as Record<string, unknown> };
  } catch {
    return null;
  }
}

export interface DonePayload {
  answer: string;
  sources: Source[];
  conversationId: string;
  latencyMs: number;
}

export interface StreamHandlers {
  onSources?: (sources: Source[], conversationId: string) => void;
  onToken?: (text: string) => void;
  onDone?: (payload: DonePayload) => void;
  onError?: (detail: string) => void;
}

export async function fetchReady(signal?: AbortSignal): Promise<ReadyInfo | null> {
  try {
    const response = await fetch(apiUrl('/ready'), { signal });
    return (await response.json()) as ReadyInfo;
  } catch {
    return null;
  }
}

export async function streamChat(
  query: string,
  conversationId: string | null,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(apiUrl('/api/v1/chat/stream'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({ query, conversation_id: conversationId }),
    signal,
  });

  if (!response.ok) {
    let detail = `Erreur du serveur (HTTP ${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === 'string') detail = body.detail;
    } catch {
      // corps non JSON : on garde le message générique
    }
    throw new Error(detail);
  }
  if (!response.body) {
    throw new Error("Le navigateur ne prend pas en charge les réponses en streaming.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finished = false;

  const dispatch = (block: string): void => {
    const sse = parseSseBlock(block);
    if (!sse) return;
    const { event, data } = sse;
    if (event === 'sources') {
      handlers.onSources?.(
        (data.sources as Source[]) ?? [],
        typeof data.conversation_id === 'string' ? data.conversation_id : '',
      );
    } else if (event === 'token') {
      handlers.onToken?.(typeof data.text === 'string' ? data.text : '');
    } else if (event === 'done') {
      finished = true;
      handlers.onDone?.({
        answer: typeof data.answer === 'string' ? data.answer : '',
        sources: (data.sources as Source[]) ?? [],
        conversationId: typeof data.conversation_id === 'string' ? data.conversation_id : '',
        latencyMs: typeof data.latency_ms === 'number' ? data.latency_ms : 0,
      });
    } else if (event === 'error') {
      finished = true;
      handlers.onError?.(typeof data.detail === 'string' ? data.detail : 'Erreur inconnue.');
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatch(block);
      if (finished) {
        await reader.cancel().catch(() => undefined);
        return;
      }
      boundary = buffer.indexOf('\n\n');
    }
  }
  if (buffer.trim() && !finished) dispatch(buffer);
}
