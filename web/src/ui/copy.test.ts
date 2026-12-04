// House style: no em dashes in anything players see. Every page, rule doc and AI prompt is
// scanned with its comments stripped (comments are for developers and may keep theirs).
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, resolve, sep } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '../../..');

const ORIGINAL_PAGES = [
  'web/public/rules.html', 'web/public/quick-reference.html', 'web/public/privacy.html', 'web/public/play-anywhere.html', 'web/public/pages.css',
  'docs/RULES.md', 'ai_art_critic.py', 'server/src/critic/critic.ts',
  'web/host.html', 'web/player.html', 'web/tv.html',
  'web/index.html', 'web/public/terms.html', 'web/404.html', 'web/contact.html', 'web/public/site.css', 'web/src/site/main.ts', 'web/src/site/contact.ts',
];

/** The React app: everything under web/src except the simulator and tests. */
function reactSources(dir = join(ROOT, 'web/src')): string[] {
  return readdirSync(dir).flatMap((f) => {
    const p = join(dir, f);
    if (statSync(p).isDirectory()) return f === 'sim' ? [] : reactSources(p);
    if (!/\.(tsx?|css)$/.test(f) || /\.test\.tsx?$/.test(f)) return [];
    return [relative(ROOT, p).split(sep).join('/')];
  });
}

/** Drop comments (block, line, HTML, Python) so only shipped text is left. Errs on stripping too much. */
function stripComments(src: string, file: string): string {
  let s = src;
  if (file.endsWith('.md')) return s;
  if (file.endsWith('.py')) return s.replace(/(^|\s)#.*$/gm, '$1');
  const blank = (m: string) => m.replace(/[^\n]/g, ''); // keep line numbers
  if (file.endsWith('.html')) s = s.replace(/<!--[\s\S]*?-->/g, blank);
  s = s.replace(/\/\*[\s\S]*?\*\//g, blank);
  if (!file.endsWith('.css')) s = s.replace(/(^|[^:\\'"`])\/\/.*$/gm, '$1');
  return s;
}

// An em dash, or an en dash spaced like one (ranges like 1–5 are fine)
const DASHES = new RegExp(`${String.fromCharCode(0x2014)}|\\s${String.fromCharCode(0x2013)}\\s`);

describe('player-facing copy has no em dashes', () => {
  const files = [...ORIGINAL_PAGES, ...reactSources()];
  it('scans the React app as well as the original pages', () => {
    expect(files).toContain('web/src/host/TurnPanel.tsx');
    expect(files.some((f) => f.startsWith('web/src/sim/'))).toBe(false);
  });
  it.each(files)('%s', (file) => {
    const text = stripComments(readFileSync(join(ROOT, file), 'utf8'), file);
    const hits = text.split(/\r?\n/).map((l, i) => [i + 1, l.trim()] as const).filter(([, l]) => DASHES.test(l));
    expect(hits.map(([n, l]) => `${n}: ${l.slice(0, 120)}`)).toEqual([]);
  });
  it('the dash check and comment stripper catch what they should and keep strings and URLs', () => {
    const em = String.fromCharCode(0x2014);
    expect(DASHES.test(`a ${em} b`)).toBe(true);
    expect(DASHES.test(`a ${String.fromCharCode(0x2013)} b`)).toBe(true);
    expect(DASHES.test(`pages 1${String.fromCharCode(0x2013)}5`)).toBe(false);
    expect(stripComments(`say('a ${em} b'); // c ${em} d`, 'x.js')).toContain(em);
    expect(stripComments(`say('a'); // c ${em} d`, 'x.js')).not.toContain(em);
    expect(stripComments(`fetch("http://x") /* ${em} */`, 'x.ts')).toBe('fetch("http://x") ');
    expect(stripComments(`<p>ok</p><!-- ${em} -->`, 'x.html')).toBe('<p>ok</p>');
    expect(stripComments(`x = "a" # ${em}`, 'x.py')).not.toContain(em);
  });
});

// The product is YuleDuel (one word; the owner, 2026-11-23). The names it had before must not come
// back on a screen, a page or in what the critic says. (Storage keys like jingleBrawl_host_room and
// the rules file's name are not the product's name: neither has the space.)
const OLD_NAMES = /jingle brawl|yuel|yule duel(?!l)/i;

describe('the product is called YuleDuel everywhere a player looks', () => {
  const files = [...ORIGINAL_PAGES, ...reactSources()].filter((f) => f !== 'web/src/ui/copy.test.ts');
  it.each(files)('%s', (file) => {
    const text = stripComments(readFileSync(join(ROOT, file), 'utf8'), file);
    const hits = text.split(/\r?\n/).map((l, i) => [i + 1, l.trim()] as const).filter(([, l]) => OLD_NAMES.test(l.slice(0, 2000)));
    expect(hits.map(([n, l]) => `${n}: ${l.slice(0, 120)}`)).toEqual([]);
  });
  it('the pages say the name', () => {
    for (const page of ['web/host.html', 'web/player.html', 'web/tv.html', 'web/index.html', 'web/public/rules.html', 'web/public/quick-reference.html', 'web/public/privacy.html', 'web/public/terms.html', 'web/404.html', 'web/public/play-anywhere.html']) {
      expect(readFileSync(join(ROOT, page), 'utf8'), page).toMatch(/<title>YuleDuel\b/);
    }
  });
  it('catches the old names and lets the new one, the award and the storage keys through', () => {
    for (const old of ['Jingle Brawl', 'Yuel Duel', 'Yule Duel', 'yuel-duel']) expect(OLD_NAMES.test(old)).toBe(true);
    for (const ok of ['YuleDuel', 'Yule Dueller', 'jingleBrawl_host_room', 'Jingle Chips']) expect(OLD_NAMES.test(ok)).toBe(false);
  });
  it('the retired Google Docs export is gone and nothing links to it', () => {
    expect(readdirSync(join(ROOT, 'web/public'))).not.toContain('JingleBrawlV2.html');
    for (const page of ['rules.html', 'quick-reference.html', 'privacy.html']) {
      expect(readFileSync(join(ROOT, 'web/public', page), 'utf8')).not.toContain('JingleBrawlV2');
    }
  });
  it('the rule pages share one stylesheet and carry no styles or scripts of their own', () => {
    for (const page of ['rules.html', 'quick-reference.html', 'privacy.html', 'terms.html', 'play-anywhere.html']) {
      const html = readFileSync(join(ROOT, 'web/public', page), 'utf8');
      expect(html, page).toContain('<link rel="stylesheet" href="pages.css">');
      expect(html, page).not.toMatch(/<style|style="|<script(?![^>]*(?:src=|type="application\/ld\+json"))|\son[a-z]+=/);   // (a structured-data block is data: nothing runs)
    }
    // the front door and the 404 page are served at any depth (/, /no/such/page): the same sheet, root-absolute
    for (const page of ['web/index.html', 'web/404.html', 'web/contact.html']) {
      const html = readFileSync(join(ROOT, page), 'utf8');
      expect(html, page).toContain('<link rel="stylesheet" href="/pages.css">');
      expect(html, page).not.toMatch(/<style|style="|<script(?![^>]*(?:src=|type="application\/ld\+json"))|\son[a-z]+=/);   // (a structured-data block is data: nothing runs)
      expect(html, page).not.toMatch(/(src|href)="(?!\/|#|https?:|mailto:)/);   // nothing relative
    }
  });
  it('the pages give one contact address, the site\'s own, and link the contact page; a missing governing law is marked, never made up', () => {
    for (const page of ['web/public/terms.html', 'web/public/privacy.html', 'web/contact.html']) {
      const html = readFileSync(join(ROOT, page), 'utf8');
      expect(html, page).toContain('href="mailto:grump@yuleduel.com"');
      expect(html.match(/[a-z0-9._-]+@[a-z0-9-]+\.[a-z]{2,}/gi)!.every((a) => a === 'grump@yuleduel.com'), page).toBe(true);
      expect(html, page).not.toMatch(/data-todo="contact"/);
    }
    for (const page of ['web/index.html', 'web/404.html', 'web/public/rules.html', 'web/public/quick-reference.html', 'web/public/privacy.html', 'web/public/terms.html', 'web/public/play-anywhere.html']) {
      expect(readFileSync(join(ROOT, page), 'utf8'), page).toContain('<a href="/contact.html">Contact</a>');
    }
    expect(readFileSync(join(ROOT, 'web/public/terms.html'), 'utf8')).toMatch(/data-todo="governing-law"/);
  });
});

// Players and hosts read "the shared screen" (the owner, 2026-11-28): it is often a laptop, a projector or a
// tablet. "TV" is only the code's name for it (`tv.html`, kind 'tv', `--tvu`). "a TV" stays fine (a list of devices).
const TV_AS_THE_SCREEN = /\b(?:the|The|on|to) TV\b|\bTV screen\b|>\s*TV\s*</;

describe('the room-wide screen is "the shared screen", never "the TV", in shipped text', () => {
  const files = [...ORIGINAL_PAGES, 'README.md', ...reactSources()].filter((f) => f !== 'web/src/ui/copy.test.ts');
  it.each(files)('%s', (file) => {
    const text = stripComments(readFileSync(join(ROOT, file), 'utf8'), file);
    const hits = text.split(/\r?\n/).map((l, i) => [i + 1, l.trim()] as const).filter(([, l]) => TV_AS_THE_SCREEN.test(l));
    expect(hits.map(([n, l]) => `${n}: ${l.slice(0, 120)}`)).toEqual([]);
  });
  it('scans the static pages and the rules doc', () => {
    for (const f of ['web/index.html', 'web/public/rules.html', 'web/public/quick-reference.html', 'web/public/privacy.html', 'web/public/terms.html', 'web/404.html', 'web/public/play-anywhere.html', 'docs/RULES.md']) expect(files).toContain(f);
  });
  it('catches the old wording and lets the allowed one through', () => {
    for (const bad of ['Watch the TV!', 'Type the code on the TV.', 'The TV screen', '<span class="tag tv">TV</span>', 'to TV']) expect(TV_AS_THE_SCREEN.test(bad), bad).toBe(true);
    for (const ok of ['A TV, a laptop or a projector', "kind: 'tv'", 'tv.html', 'Watch the shared screen!', '--tvu']) expect(TV_AS_THE_SCREEN.test(ok), ok).toBe(false);
  });
});

// A game can be played at any hour (the owner, 2026-12-04): the occasion is "the party", one sitting is "a game".
// "midnight" is fine (it is a deadline, not when people play), and so is the Silent Night award (a carol's name).
const TIME_OF_DAY = /(?<![-_#.\w])(?:nights?|tonight|evenings?)(?![-_\w(=])/i;
const sayNoNight = (l: string) => TIME_OF_DAY.test(l.replace(/<[^>]*>/g, ' ').replace(/Silent Night/g, ''));

describe('shipped text never says when in the day a game is played: no "night", "tonight" or "evening"', () => {
  const files = [...ORIGINAL_PAGES, ...reactSources()].filter((f) => f !== 'web/src/ui/copy.test.ts' && !f.endsWith('.css') && !f.endsWith('.py') && f !== 'server/src/critic/critic.ts');
  it.each(files)('%s', (file) => {
    const text = stripComments(readFileSync(join(ROOT, file), 'utf8'), file);
    const hits = text.split(/\r?\n/).map((l, i) => [i + 1, l.trim()] as const).filter(([, l]) => sayNoNight(l));
    expect(hits.map(([n, l]) => `${n}: ${l.slice(0, 160)}`)).toEqual([]);
  });
  it('catches the words and lets class names, midnight and the award through', () => {
    for (const bad of ['How the night works', "Tonight's awards", 'for the evening', 'What a night!', '"Night\'s end"']) expect(sayNoNight(bad), bad).toBe(true);
    for (const ok of ['<section class="night" id="night">How a game goes</section>', 'Grudges expire at midnight.', "['silent_night', 'Silent Night', 'tree'", '<a href="#night">', 'hm-night', 'a fortnight']) expect(sayNoNight(ok), ok).toBe(false);
  });
});
