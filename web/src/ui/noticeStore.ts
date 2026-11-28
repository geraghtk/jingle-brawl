// The one-time notice about what this device keeps: its words and whether it was dismissed. Shared by the
// React pages (ui/Notice.tsx: the join screen, the console's Setup) and the landing page (site/notice.ts),
// so all three say the same thing and one OK dismisses it everywhere on this site. No React, no DOM beyond
// localStorage, which may be missing or refuse (a private window): then the notice simply shows again.

/** Raise this when the words change in a way people should read again: the notice comes back for everyone. */
export const NOTICE_VERSION = 1;
export const NOTICE_KEY = 'jb_notice';
export const NOTICE_TEXT = 'YuleDuel uses no cookies and no tracking. Your device remembers your seat and your sound settings, nothing else.';
export const NOTICE_LABEL = 'About what this site keeps';

/** Has this device dismissed the current notice? */
export function noticeDismissed(): boolean {
  try { return Number(localStorage.getItem(NOTICE_KEY)) >= NOTICE_VERSION; } catch { return false; }
}

/** Remember the OK (just the notice's version number). */
export function dismissNotice(): void {
  try { localStorage.setItem(NOTICE_KEY, String(NOTICE_VERSION)); } catch { /* not remembered: it shows again next time */ }
}

/** Keep the page's last lines clear of the bar: the page gets room at its foot as tall as the bar. */
export function reserveRoom(bar: HTMLElement): () => void {
  const root = document.documentElement;
  const fit = () => root.style.setProperty('--yd-notice-h', `${Math.ceil(bar.getBoundingClientRect().height)}px`);
  fit();
  root.classList.add('yd-has-notice');
  const watch = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(fit) : null;
  watch?.observe(bar);
  return () => {
    watch?.disconnect();
    root.classList.remove('yd-has-notice');
    root.style.removeProperty('--yd-notice-h');
  };
}
