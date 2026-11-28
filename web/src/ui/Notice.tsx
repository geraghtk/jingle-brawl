// The one-time notice bar for the app's pages that come before a game: the phone's join screen and the console's
// Setup. Never during a game and never on the shared screen (those pages do not render it). The landing page
// draws the same markup from site/notice.ts.
import { useEffect, useRef, useState } from 'react';
import { dismissNotice, NOTICE_LABEL, NOTICE_TEXT, noticeDismissed, reserveRoom } from './noticeStore';
import './notice.css';

/** `side`: which corner on a wide screen (Setup's settings fill the right, so its notice sits under Create on the left). */
export function Notice({ privacyHref = 'privacy.html', side = 'right' }: { privacyHref?: string; side?: 'left' | 'right' }) {
  const [open, setOpen] = useState(() => !noticeDismissed());
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => (open && bar.current ? reserveRoom(bar.current) : undefined), [open]);
  if (!open) return null;
  return (
    <div ref={bar} className={`yd-notice${side === 'left' ? ' left' : ''}`} role="region" aria-label={NOTICE_LABEL} data-testid="notice">
      <p className="yd-notice-text">{NOTICE_TEXT}</p>
      <div className="yd-notice-actions">
        <a className="yd-notice-link" href={privacyHref} target="_blank" rel="noreferrer" data-testid="notice-privacy">Privacy</a>
        <button type="button" className="yd-notice-ok" data-testid="notice-ok" onClick={() => { dismissNotice(); setOpen(false); }}>OK</button>
      </div>
    </div>
  );
}
