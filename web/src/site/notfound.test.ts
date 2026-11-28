import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { SCREEN_LINES } from '../ui/quips/screenPools';
import { lostHeading, swapHeading } from './notfound';

describe('the 404 page heading', () => {
  it('is one of the lost-page lines, whatever the dice say', () => {
    for (const r of [0, 0.3, 0.999999]) expect(SCREEN_LINES.notFound).toContain(lostHeading(() => r));
  });
  it('swaps the heading of the page, and leaves a page without one alone', () => {
    const h = { textContent: 'This page is not here' };
    const doc = { querySelector: (sel: string) => (sel === '.lost-card h1' ? h : null) } as unknown as Document;
    swapHeading(doc, () => 0.5);
    expect(h.textContent).toBe(SCREEN_LINES.notFound[Math.floor(0.5 * SCREEN_LINES.notFound.length)]);
    expect(() => swapHeading({ querySelector: () => null } as unknown as Document)).not.toThrow();
  });
  it('the static page keeps the first line for a browser without script, and loads the script from a file', () => {
    const html = readFileSync('web/404.html', 'utf8');
    expect(html).toContain(`<h1>${SCREEN_LINES.notFound[0]}</h1>`);
    expect(html).toContain('<script type="module" src="/src/site/notfound.ts"></script>');
  });
});
