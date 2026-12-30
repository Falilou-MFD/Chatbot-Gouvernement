export interface Source {
  index: number;
  title: string;
  document: string;
  page: number;
  snippet: string;
  score: number;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  pending?: boolean;
  error?: boolean;
}

export interface ReadyInfo {
  ready: boolean;
  documents?: number;
  chunks?: number;
  embedding_model?: string;
  llm_model?: string;
  error?: string | null;
}
