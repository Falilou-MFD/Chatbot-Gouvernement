import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchReady, streamChat } from './api';
import { Composer } from './components/Composer';
import { Header } from './components/Header';
import { MessageList } from './components/MessageList';
import type { ChatMessage, ReadyInfo } from './types';

const STORAGE_KEY = 'rag_gouvernement_conversation_id';
const MAX_QUERY_LENGTH = 1000;

function newId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [ready, setReady] = useState<ReadyInfo | null>(null);
  const [readyChecked, setReadyChecked] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const conversationIdRef = useRef<string | null>(localStorage.getItem(STORAGE_KEY));

  useEffect(() => {
    const controller = new AbortController();
    fetchReady(controller.signal)
      .then((info) => {
        if (!controller.signal.aborted) {
          setReady(info);
          setReadyChecked(true);
        }
      })
      .catch(() => setReadyChecked(true));
    return () => controller.abort();
  }, []);

  const updateAssistant = useCallback((id: string, updater: (message: ChatMessage) => ChatMessage) => {
    setMessages((previous) => previous.map((message) => (message.id === id ? updater(message) : message)));
  }, []);

  const saveConversationId = useCallback((conversationId: string) => {
    if (!conversationId) return;
    conversationIdRef.current = conversationId;
    localStorage.setItem(STORAGE_KEY, conversationId);
  }, []);

  const handleSend = useCallback(
    async (rawQuestion: string) => {
      const query = rawQuestion.trim();
      if (!query || isStreaming || query.length > MAX_QUERY_LENGTH) return;

      const userMessage: ChatMessage = { id: newId(), role: 'user', content: query };
      const assistantId = newId();
      setMessages((previous) => [
        ...previous,
        userMessage,
        { id: assistantId, role: 'assistant', content: '', pending: true },
      ]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        await streamChat(
          query,
          conversationIdRef.current,
          {
            onSources: (sources, conversationId) => {
              saveConversationId(conversationId);
              updateAssistant(assistantId, (message) => ({ ...message, sources }));
            },
            onToken: (text) => {
              updateAssistant(assistantId, (message) => ({ ...message, content: message.content + text }));
            },
            onDone: (payload) => {
              saveConversationId(payload.conversationId);
              updateAssistant(assistantId, (message) => ({
                ...message,
                content: payload.answer || message.content,
                sources: payload.sources,
                pending: false,
              }));
            },
            onError: (detail) => {
              updateAssistant(assistantId, (message) => ({
                ...message,
                pending: false,
                error: true,
                content: detail || 'Une erreur est survenue.',
              }));
            },
          },
          controller.signal,
        );
        updateAssistant(assistantId, (message) => ({ ...message, pending: false }));
      } catch (error) {
        const err = error as Error;
        if (err.name === 'AbortError') {
          updateAssistant(assistantId, (message) => ({
            ...message,
            pending: false,
            content: message.content || 'Réponse interrompue.',
          }));
        } else {
          updateAssistant(assistantId, (message) => ({
            ...message,
            pending: false,
            error: true,
            content: err.message || 'Impossible de contacter le service. Vérifiez que l’API est démarrée.',
          }));
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
      }
    },
    [isStreaming, saveConversationId, updateAssistant],
  );

  const handleStop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleReset = useCallback(() => {
    abortRef.current?.abort();
    setMessages([]);
    conversationIdRef.current = null;
    localStorage.removeItem(STORAGE_KEY);
  }, []);

  return (
    <div className="app">
      <Header ready={ready} readyChecked={readyChecked} hasMessages={messages.length > 0} onReset={handleReset} />
      {readyChecked && ready !== null && ready.ready === false ? (
        <div className="banner banner--warn" role="alert">
          Le service documentaire n’est pas encore prêt{ready.error ? ` : ${ready.error}` : '.'} Réessayez dans quelques instants.
        </div>
      ) : null}
      <main className="main">
        <MessageList messages={messages} onSuggestion={handleSend} disabled={isStreaming} />
      </main>
      <footer className="footer">
        <Composer onSend={handleSend} onStop={handleStop} isStreaming={isStreaming} maxLength={MAX_QUERY_LENGTH} />
        <p className="disclaimer">
          Cet assistant peut faire des erreurs. Vérifiez les informations importantes dans les documents sources.
        </p>
      </footer>
    </div>
  );
}
