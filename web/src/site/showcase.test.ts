import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { brandBar } from './showcase';

/** A class list and a document just big enough for brandBar. */
function fakeEl() {
  const set = new Set<string>();
  return { classList: { add: (c: string) => set.add(c), toggle: (c: string, on: boolean) => (on ? set.add(c) : set.delete(c)), has: (c: string) => set.has(c) } };
}

describe('the top bar and the hero logo: one brand on the first screen', () => {
  it('hides the bar brand while the hero logo is in view and shows it once the logo has scrolled away', () => {
    const logo = fakeEl(), bar = fakeEl(), root = fakeEl();
    const doc = { documentElement: root, querySelector: (s: string) => (s === '.hm-logo' ? logo : s === '.hm-bar' ? bar : null) } as unknown as Document;
    let fire: IntersectionObserverCallback = () => {};
    class IO { constructor(cb: IntersectionObserverCallback) { fire = cb; } observe() {} }
    brandBar(doc, IO);
    expect(root.classList.has('hm-js-brand')).toBe(true);
    const at = (isIntersecting: boolean) => fire([{ isIntersecting } as IntersectionObserverEntry], {} as IntersectionObserver);
    at(true);
    expect(bar.classList.has('hm-brand-on')).toBe(false);
    at(false);
    expect(bar.classList.has('hm-brand-on')).toBe(true);
    at(true);
    expect(bar.classList.has('hm-brand-on')).toBe(false);
  });
  it('without IntersectionObserver the page is left as it is (the wordmark shows)', () => {
    const root = fakeEl();
    const doc = { documentElement: root, querySelector: () => fakeEl() } as unknown as Document;
    brandBar(doc, undefined);
    expect(root.classList.has('hm-js-brand')).toBe(false);
  });
  it('the bar brand is hidden only by visibility, never display:none (the e2e specs read its text)', () => {
    const css = readFileSync('web/public/site.css', 'utf8');
    const rules = css.split('}').filter((r) => r.includes('.pg-home') && !r.includes('img'));
    expect(rules.some((r) => /visibility:\s*hidden/.test(r))).toBe(true);
    expect(rules.some((r) => /display:\s*none/.test(r))).toBe(false);
  });
});
