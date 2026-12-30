import { useEffect, useRef } from 'react';
import type { ChatMessage } from '../types';
import { MessageBubble } from './MessageBubble';

const SUGGESTIONS = [
  'Quelles sont les décisions du Conseil des ministres du 7 janvier 2026 ?',
  'Quel est le budget 2026 du ministère de la Justice ?',
  "Quelle part du budget 2026 est consacrée à l'intégration africaine ?",
  'Que prévoit le Conseil des ministres du 11 décembre 2025 pour l’enseignement supérieur ?',
];

interface MessageListProps {
  messages: ChatMessage[];
  onSuggestion: (question: string) => void;
  disabled: boolean;
}

export function MessageList({ messages, onSuggestion, disabled }: MessageListProps) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="welcome">
        <div className="welcome__badge" aria-hidden="true">
          🇸🇳
        </div>
        <h2 className="welcome__title">Posez une question sur les documents officiels</h2>
        <p className="welcome__text">
          L’assistant recherche les passages pertinents dans les communiqués des conseils des ministres et
          dans le budget 2026, puis vous répond en citant ses sources.
        </p>
        <div className="suggestions" role="group" aria-label="Questions suggérées">
          {SUGGESTIONS.map((question) => (
            <button
              key={question}
              type="button"
              className="suggestion"
              onClick={() => onSuggestion(question)}
              disabled={disabled}
            >
              {question}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="messages">
      {messages.map((message) => (
        <MessageBubble key={message.id} message={message} />
      ))}
      <div ref={endRef} />
    </div>
  );
}
