import { type FormEvent, type KeyboardEvent, useEffect, useRef, useState } from 'react';

interface ComposerProps {
  onSend: (question: string) => void;
  onStop: () => void;
  isStreaming: boolean;
  maxLength: number;
}

export function Composer({ onSend, onStop, isStreaming, maxLength }: ComposerProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = 'auto';
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [value]);

  const submit = () => {
    const question = value.trim();
    if (!question || isStreaming) return;
    onSend(question);
    setValue('');
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    submit();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  };

  const remaining = maxLength - value.length;

  return (
    <form className="composer" onSubmit={handleSubmit}>
      <label className="sr-only" htmlFor="question">
        Votre question
      </label>
      <textarea
        id="question"
        ref={textareaRef}
        className="composer__input"
        placeholder="Posez votre question… (Entrée pour envoyer, Maj+Entrée pour un saut de ligne)"
        rows={1}
        value={value}
        maxLength={maxLength}
        onChange={(event) => setValue(event.target.value)}
        onKeyDown={handleKeyDown}
        disabled={isStreaming}
      />
      <div className="composer__footer">
        <span className={`composer__counter ${remaining < 100 ? 'composer__counter--warn' : ''}`}>
          {value.length}/{maxLength}
        </span>
        {isStreaming ? (
          <button type="button" className="btn btn--stop" onClick={onStop}>
            Arrêter
          </button>
        ) : (
          <button type="submit" className="btn btn--primary" disabled={!value.trim()}>
            Envoyer
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M4 12h15M13 6l6 6-6 6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        )}
      </div>
    </form>
  );
}
