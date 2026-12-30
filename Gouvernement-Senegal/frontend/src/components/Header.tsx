import type { ReadyInfo } from '../types';

interface HeaderProps {
  ready: ReadyInfo | null;
  readyChecked: boolean;
  hasMessages: boolean;
  onReset: () => void;
}

export function Header({ ready, readyChecked, hasMessages, onReset }: HeaderProps) {
  const isUp = ready?.ready === true;
  let statusLabel = 'Vérification du service…';
  let statusClass = 'status status--pending';
  if (readyChecked) {
    if (isUp) {
      statusLabel = `Service en ligne · ${ready?.documents ?? 0} documents indexés`;
      statusClass = 'status status--ok';
    } else {
      statusLabel = 'Service indisponible';
      statusClass = 'status status--down';
    }
  }

  return (
    <header className="header">
      <div className="header__inner">
        <div className="brand">
          <div className="brand__logo" aria-hidden="true">
            <span className="brand__logo-dot" />
          </div>
          <div>
            <p className="brand__eyebrow">République du Sénégal</p>
            <h1 className="brand__title">Assistant documentaire</h1>
          </div>
        </div>
        <div className="header__actions">
          <span className={statusClass} role="status">
            <span className="status__dot" aria-hidden="true" />
            {statusLabel}
          </span>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onReset}
            disabled={!hasMessages}
            title="Effacer la conversation en cours"
          >
            Nouvelle conversation
          </button>
        </div>
      </div>
    </header>
  );
}
