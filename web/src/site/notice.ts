// The landing page's copy of the one-time notice (the React pages have ui/Notice.tsx): the same words, markup and
// stylesheet, built here because the page is static and its CSP allows no inline script.
import { dismissNotice, NOTICE_LABEL, NOTICE_TEXT, noticeDismissed, reserveRoom } from '../ui/noticeStore';
import '../ui/notice.css';

export function showNotice(doc: Document = document): HTMLElement | null {
  if (noticeDismissed()) return null;
  const bar = doc.createElement('div');
  bar.className = 'yd-notice';
  bar.setAttribute('role', 'region');
  bar.setAttribute('aria-label', NOTICE_LABEL);
  bar.dataset.testid = 'notice';
  const text = doc.createElement('p');
  text.className = 'yd-notice-text';
  text.textContent = NOTICE_TEXT;
  const actions = doc.createElement('div');
  actions.className = 'yd-notice-actions';
  const link = doc.createElement('a');
  link.className = 'yd-notice-link';
  link.href = '/privacy.html';
  link.textContent = 'Privacy';
  link.dataset.testid = 'notice-privacy';
  const ok = doc.createElement('button');
  ok.type = 'button';
  ok.className = 'yd-notice-ok';
  ok.textContent = 'OK';
  ok.dataset.testid = 'notice-ok';
  actions.append(link, ok);
  bar.append(text, actions);
  doc.body.append(bar);
  const release = reserveRoom(bar);
  ok.addEventListener('click', () => { dismissNotice(); release(); bar.remove(); });
  return bar;
}
