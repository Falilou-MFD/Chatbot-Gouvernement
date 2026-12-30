import type { ChatMessage } from '../types';
import { extractCitations } from '../utils/citations';
import { Markdown } from './Markdown';

interface MessageBubbleProps {
  message: ChatMessage;
}

export function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user';
  const cited = new Set(extractCitations(isUser ? '' : message.content));
  const showSources = !isUser && message.sources && message.sources.length > 0;

  return (
    <article className={`message ${isUser ? 'message--user' : 'message--assistant'}`}>
      <div className={`avatar ${isUser ? 'avatar--user' : 'avatar--assistant'}`} aria-hidden="true">
        {isUser ? 'Vous' : 'IA'}
      </div>
      <div className="message__body">
        <div className={`bubble ${message.error ? 'bubble--error' : ''}`}>
          {isUser ? (
            <p className="bubble__user-text">{message.content}</p>
          ) : message.pending && !message.content ? (
            <span className="typing" aria-label="L'assistant rédige une réponse">
              <span />
              <span />
              <span />
            </span>
          ) : (
            <>
              {message.error ? (
                <p className="bubble__error-label">Une erreur est survenue</p>
              ) : null}
              <Markdown content={message.content} />
              {message.pending && message.content ? <span className="cursor" aria-hidden="true" /> : null}
            </>
          )}
        </div>

        {showSources ? (
          <section className="sources" aria-label="Sources utilisées">
            <h2 className="sources__title">Sources ({message.sources!.length})</h2>
            <ol className="sources__list">
              {message.sources!.map((source) => {
                const isCited = cited.size === 0 || cited.has(source.index);
                return (
                  <li
                    key={`${source.document}-${source.page}-${source.index}`}
                    className={`source-card ${isCited ? 'source-card--cited' : ''}`}
                  >
                    <div className="source-card__head">
                      <span className="source-card__index">[{source.index}]</span>
                      <span className="source-card__title">{source.title}</span>
                      <span className="source-card__meta">
                        p. {source.page} · {source.document}
                      </span>
                    </div>
                    <p className="source-card__snippet">{source.snippet}</p>
                    <span className="source-card__score" title="Score de pertinence (similarité cosinus)">
                      pertinence {Math.round(source.score * 100)}%
                    </span>
                  </li>
                );
              })}
            </ol>
          </section>
        ) : null}
      </div>
    </article>
  );
}
