import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { brandBar, HERO_HOLD_MS, heroShow, REVEAL, revealSteps } from './showcase';

/** A class list and a document just big enough for brandBar. */
function fakeEl() {
  const set = new Set<string>();
  return { classList: { add: (c: string) => set.add(c), toggle: (c: string, on: boolean) => (on ? set.add(c) : set.delete(c)), has: (c: string) => set.has(c) } };
}

describe('the top bar: tall with the full logo at the top of the page, slim once it scrolls', () => {
  it('is tall while the top of the page is in view and slim once it has scrolled away', () => {
    const top = fakeEl(), bar = fakeEl(), root = fakeEl();
    const doc = { documentElement: root, querySelector: (s: string) => (s === '.hm-top' ? top : s === '.hm-bar' ? bar : null) } as unknown as Document;
    let fire: IntersectionObserverCallback = () => {};
    class IO { constructor(cb: IntersectionObserverCallback) { fire = cb; } observe() {} }
    brandBar(doc, IO);
    expect(root.classList.has('hm-js-brand')).toBe(true);
    const at = (isIntersecting: boolean) => fire([{ isIntersecting } as IntersectionObserverEntry], {} as IntersectionObserver);
    at(true);
    expect(bar.classList.has('hm-small')).toBe(false);
    at(false);
    expect(bar.classList.has('hm-small')).toBe(true);
    at(true);
    expect(bar.classList.has('hm-small')).toBe(false);
  });
  it('without IntersectionObserver the page is left as it is (the tall, solid bar)', () => {
    const root = fakeEl();
    const doc = { documentElement: root, querySelector: () => fakeEl() } as unknown as Document;
    brandBar(doc, undefined);
    expect(root.classList.has('hm-js-brand')).toBe(false);
  });
  it('the page has the marker, one full logo (in the bar, not the hero) and both brands in the bar', () => {
    const html = readFileSync('web/index.html', 'utf8');
    expect(html).toContain('class="hm-top"');
    expect(html.match(/\/site\/logo\.webp/g)?.length).toBe(1);
    expect(html).toMatch(/class="pg-home hm-brand"[\s\S]*?hm-bar-logo[\s\S]*?hm-bar-small[\s\S]*?<\/a>/);
  });
  it('either brand is hidden only by visibility, never display:none (the e2e specs read its text)', () => {
    const css = readFileSync('web/public/site.css', 'utf8');
    const rules = css.split('}').filter((r) => /\.hm-bar-(small|logo)/.test(r.split('{')[0] ?? ''));
    expect(rules.some((r) => /visibility:\s*hidden/.test(r))).toBe(true);
    expect(rules.some((r) => /display:\s*none/.test(r))).toBe(false);
  });
});

describe('the landing page: one tagline place, no tags on the game tiles, playing apart has a section', () => {
  const html = readFileSync('web/index.html', 'utf8');
  const css = readFileSync('web/public/site.css', 'utf8');
  it('the bar is white in both states: no rule makes it transparent', () => {
    const rules = css.split('}').filter((r) => /\.hm-bar\b/.test(r.split('{')[0] ?? ''));
    expect(rules.length).toBeGreaterThan(0);
    expect(rules.some((r) => /background(-color)?:\s*transparent/.test(r))).toBe(false);
  });
  it('the tagline is beside the logo in the bar and under the headline, and the styles show only one at a time', () => {
    expect(html).toMatch(/class="hm-bar-tag">A game of <span>high stakes<\/span>, <span>low blows<\/span>, and <span>questionable gifts<\/span>\.<\/p>/);
    expect(html).toMatch(/class="hm-tag">A game of/);
    expect(css).toMatch(/@media \(min-width: 1100px\) \{\s*\.hm-bar-tag \{ display: block; \}[^{}]*\.hm-bar \.hm-bar-tag \{ margin-left: -\d+px; \}\s*\.hm-tag \{ display: none; \}/);   // (pulled in beside the logo: the brand's box is wider than the logo)
  });
  it('on a phone the tagline is in the white bar, on its own line under the logo and Host a game, and not under the headline; it goes when the bar slims', () => {
    const phone = css.slice(css.indexOf('a phone: the tall bar has two lines'));
    expect(phone).toMatch(/\.hm-bar \.pg-bar-in \{ flex-wrap: wrap;/);
    expect(phone).toMatch(/\.hm-bar \.hm-bar-tag \{ display: block; order: 9; flex: 0 0 100%;/);
    expect(phone).toMatch(/\.hm-bar\.hm-small \.hm-bar-tag \{ display: none; \}/);
    expect(phone).toMatch(/\.hm-copy \.hm-tag \{ display: none; \}/);
    // between a phone and a wide screen nothing hides the one under the headline
    expect(css.match(/\.hm-tag \{ display: none; \}/g)).toHaveLength(2);
  });
  it('the built-in game tiles carry no who-plays tags', () => {
    const built = html.slice(html.indexOf('hm-built'), html.indexOf('hm-way-foot', html.indexOf('hm-built')));
    expect(built.match(/<li>/g)?.length).toBe(10);
    expect(built).not.toContain('class="tag');
  });
  it("Elf Snowball Chaos has its own sticker, and the snowboard game has its tile", () => {
    const built = html.slice(html.indexOf('hm-built'), html.indexOf('hm-way-foot', html.indexOf('hm-built')));
    expect(built).toMatch(/game-towers"><img src="\/site\/game-snowball\.webp"/);
    expect(built).toMatch(/game-snowcross"><img src="\/art\/icons\/snowboard\.webp"/);
    expect(html).toContain('Ten built in');
  });
  it('each step has its number beside its picture, not inside it', () => {
    expect(html.match(/<span class="hm-n" aria-hidden="true">\d<\/span>\s*<div class="hm-art"/g)?.length).toBe(4);
  });
  it('playing together or apart is a section of its own, linked from the bar and to the guide', () => {
    const sec = html.slice(html.indexOf('id="anywhere"'), html.indexOf('hm-moments'));
    expect(sec).toContain('In one room');
    expect(sec).toContain('On a video call');
    expect(sec).toContain('href="/play-anywhere.html"');
    expect(html).toContain('<a href="#anywhere">Play anywhere</a>');
  });
  it('the games section has one handwritten note, not three', () => {
    const sec = html.slice(html.indexOf('id="games"'), html.indexOf('id="anywhere"'));
    expect((sec.match(/hm-aside|hm-scrawl|way-room[\s\S]*?hm-way-foot/g) ?? []).length).toBe(1);
  });
});

describe("the steps' pictures", () => {
  it('a picture fills in the moment any of it is on screen: a card that shows is never an empty frame', () => {
    const art = fakeEl(), root = fakeEl();
    const doc = { documentElement: root, querySelectorAll: (s: string) => (s === '.hm-art' ? [art] : []) } as unknown as Document;
    let fire: IntersectionObserverCallback = () => {}, opts: IntersectionObserverInit | undefined;
    const unobserved: unknown[] = [];
    class IO { constructor(cb: IntersectionObserverCallback, o?: IntersectionObserverInit) { fire = cb; opts = o; } observe() {} unobserve(e: unknown) { unobserved.push(e); } }
    revealSteps(doc, IO as unknown as typeof IntersectionObserver);
    expect(root.classList.has('hm-js')).toBe(true);
    // (it waited for a fifth of the picture to clear the bottom eighth of the window: on a tall screen the top of
    //  the next card showed as an empty coloured box)
    expect(opts).toEqual({ rootMargin: '0px', threshold: 0 });
    expect(REVEAL.threshold).toBe(0);
    fire([{ isIntersecting: false, target: art } as unknown as IntersectionObserverEntry], {} as IntersectionObserver);
    expect(art.classList.has('is-in')).toBe(false);
    fire([{ isIntersecting: true, target: art } as unknown as IntersectionObserverEntry], {} as IntersectionObserver);
    expect(art.classList.has('is-in')).toBe(true);
    expect(unobserved).toEqual([art]);
  });
});

// The landing page says outright that there is a second race: Party points, whatever anyone unwraps.
describe('the score band under the four steps', () => {
  const html = readFileSync('web/index.html', 'utf8'), rules = readFileSync('web/public/rules.html', 'utf8');
  const band = html.slice(html.indexOf('class="hm-score"'), html.indexOf('<!-- the games:'));
  it('sits inside "How a YuleDuel plays", after the four steps, and links to the rule page\'s score section (which exists)', () => {
    expect(html.indexOf('class="hm-score"')).toBeGreaterThan(html.indexOf('</ol>'));
    expect(html.indexOf('class="hm-score"')).toBeLessThan(html.indexOf('id="games"'));
    expect(band).toContain('<h3>Lose the gift, win the party.</h3>');
    expect(band).toMatch(/href="\/rules\.html#score"/);
    expect(rules).toMatch(/<section class="sec" id="score"/);
  });
  it('names the three ways to score with what the rules pay for them, and says a call plainly', () => {
    expect(band).toMatch(/Play a game<\/b><span>Up to 3 points/);
    expect(band).toMatch(/Fight a duel<\/b><span>1 point</);
    expect(band).toMatch(/Pick a duel's winner<\/b><span>Half a point</);
    expect(rules).toMatch(/1 per duel fought/);
    expect(rules).toMatch(/half a point per right call/);
    expect(rules).toMatch(/3, 2 and 1 Party points/);
    expect(band).not.toMatch(/calling it right|—|\bTV\b/);
  });
});

describe('the hero picture changes: the bidding reveal, then three games', () => {
  /** A slide: a class list and its aria-hidden. */
  function slide(on: boolean) {
    const set = new Set<string>(on ? ['is-on'] : []); const attrs: Record<string, string> = on ? {} : { 'aria-hidden': 'true' };
    return { set, attrs, classList: { toggle: (c: string, yes: boolean) => (yes ? set.add(c) : set.delete(c)) }, setAttribute: (k: string, v: string) => { attrs[k] = v; }, removeAttribute: (k: string) => { delete attrs[k]; } };
  }
  function page(n = 4) {
    const groups: Record<string, ReturnType<typeof slide>[]> = { '.hm-tv .hm-slide': [], '.hm-phone .hm-slide': [], '.hm-cap .hm-slide': [] };
    for (const g of Object.values(groups)) for (let i = 0; i < n; i++) g.push(slide(i === 0));
    const on: Record<string, () => void> = {};
    const fig = { querySelectorAll: (s: string) => groups[s] || [], addEventListener: (e: string, f: () => void) => { on[e] = f; } };
    const doc = { hidden: false, querySelector: (s: string) => (s === '.hm-show' ? fig : null) };
    let tick = () => {}, ms = 0;
    heroShow(doc as unknown as Document, (fn, every) => { tick = fn; ms = every; });
    const shown = () => Object.values(groups).map((g) => g.findIndex((x) => x.set.has('is-on')));
    return { doc, groups, on, tick: () => tick(), ms: () => ms, shown };
  }
  it('the shared screen, the phone and the line move on together, one at a time, and round again', () => {
    const p = page();
    expect(p.ms()).toBe(HERO_HOLD_MS);
    expect(p.shown()).toEqual([0, 0, 0]);
    p.tick(); expect(p.shown()).toEqual([1, 1, 1]);
    for (const g of Object.values(p.groups)) expect(g.map((x) => x.attrs['aria-hidden'])).toEqual(['true', undefined, 'true', 'true']);   // (only the one showing is read out)
    p.tick(); p.tick(); expect(p.shown()).toEqual([3, 3, 3]);
    p.tick(); expect(p.shown()).toEqual([0, 0, 0]);
  });
  it('it holds while a pointer is over it, and while the page is hidden', () => {
    const p = page();
    p.on.pointerenter(); p.tick(); expect(p.shown()).toEqual([0, 0, 0]);
    p.on.pointerleave(); p.tick(); expect(p.shown()).toEqual([1, 1, 1]);
    p.doc.hidden = true; p.tick(); expect(p.shown()).toEqual([1, 1, 1]);
  });
  it('the page has four pictures of each kind, the first showing, and every picture is one the site has', () => {
    const html = readFileSync('web/index.html', 'utf8');
    const fig = html.slice(html.indexOf('<figure class="hm-show">'), html.indexOf('</figure>'));
    const part = (cls: string) => fig.slice(fig.indexOf(`class="${cls}"`)).split('</div>')[0].split('</figcaption>')[0];
    for (const cls of ['hm-tv', 'hm-phone', 'hm-cap']) {
      const slides = part(cls).match(/class="hm-slide[^"]*"/g) || [];
      expect(slides, cls).toHaveLength(4);
      expect(slides[0], cls).toContain('is-on');
      expect(slides.slice(1).some((x) => x.includes('is-on')), cls).toBe(false);
    }
    for (const src of fig.match(/\/site\/[a-z-]+\.webp/g) || []) expect(() => readFileSync('web/public' + src), src).not.toThrow();
  });
});

describe('the Watch page', () => {
  const page = readFileSync('web/public/watch.html', 'utf8');
  it('opens with the narrated how-to-play film, then the silent one of the real screens, and every file is there', () => {
    const films = [...page.matchAll(/<source src="([^"]+)"/g)].map((m) => m[1]);
    expect(films).toEqual(['site/tour.mp4', 'site/walkthrough.mp4']);
    const files = [...films, ...[...page.matchAll(/poster="([^"]+)"/g)].map((m) => m[1]), ...[...page.matchAll(/<img src="([^"]+)"/g)].map((m) => m[1])];
    for (const f of files) expect(readFileSync(`web/public/${f}`).length, f).toBeGreaterThan(0);
  });
});
