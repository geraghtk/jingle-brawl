// The 404 page's heading: one of the lost-page lines (ui/quips/screenPools.ts `notFound`), picked in the browser
// because the page is static and its CSP allows no inline script. The HTML keeps the first line for a browser
// that runs no script.
import { SCREEN_LINES } from '../ui/quips/screenPools';

export function lostHeading(random: () => number = Math.random): string {
  const pool = SCREEN_LINES.notFound;
  return pool[Math.min(pool.length - 1, Math.floor(random() * pool.length))]!;
}

export function swapHeading(doc: Document = document, random?: () => number): void {
  const h = doc.querySelector('.lost-card h1');
  if (h) h.textContent = lostHeading(random);
}

if (typeof document !== 'undefined') swapHeading();
