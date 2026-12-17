// What a search engine and a link preview need from the site: one address per page, a sitemap of exactly the
// public pages, a robots file that names it, and the words people search for on the front door.
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '../../..');
const read = (f: string) => readFileSync(resolve(ROOT, f), 'utf8');
const SITE = 'https://yuleduel.com';
/** Every page a visitor can land on from a search, and its one address. */
const PUBLIC: Record<string, string> = {
  'web/index.html': '/', 'web/public/rules.html': '/rules.html', 'web/public/quick-reference.html': '/quick-reference.html',
  'web/public/play-anywhere.html': '/play-anywhere.html', 'web/player.html': '/join', 'web/contact.html': '/contact.html',
  'web/public/privacy.html': '/privacy.html', 'web/public/terms.html': '/terms.html', 'web/public/watch.html': '/watch.html',
  'web/public/white-elephant.html': '/white-elephant.html', 'web/public/yankee-swap.html': '/yankee-swap.html',
  'web/public/dirty-santa.html': '/dirty-santa.html', 'web/public/virtual-gift-exchange.html': '/virtual-gift-exchange.html',
};

describe('the site can be found', () => {
  it.each(Object.entries(PUBLIC))('%s says its one address, and its preview picture by a whole address', (file, path) => {
    const html = read(file);
    expect(html.match(/<link rel="canonical" href="([^"]+)">/g)).toHaveLength(1);
    expect(html).toContain(`<link rel="canonical" href="${SITE}${path}">`);
    expect(html).toContain(`<meta property="og:url" content="${SITE}${path}">`);
    expect(html).toContain(`<meta property="og:image" content="${SITE}/og.png">`);
    expect(html).toMatch(/<title>[^<]{10,70}<\/title>/);
    const description = html.match(/<meta name="description" content="([^"]+)">/)?.[1] ?? '';
    expect(description.length, 'description').toBeGreaterThan(50);
    expect(html).not.toMatch(/name="robots" content="noindex"/);
  });
  it('the sitemap lists exactly those pages, and robots.txt names it and keeps the console, the shared screen and the API out', () => {
    const locs = [...read('web/public/sitemap.xml').matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]).sort();
    expect(locs).toEqual(Object.values(PUBLIC).map((p) => SITE + p).sort());
    const robots = read('web/public/robots.txt');
    expect(robots).toContain(`Sitemap: ${SITE}/sitemap.xml`);
    for (const out of ['/host.html', '/tv.html', '/api/']) expect(robots).toContain(`Disallow: ${out}`);
    expect(existsSync(resolve(ROOT, 'web/public/og.png'))).toBe(true);
  });
  it('the pages that are not for search say so', () => {
    for (const f of ['web/host.html', 'web/tv.html', 'web/404.html']) expect(read(f), f).toMatch(/<meta name="robots" content="noindex">/);
  });
  it('the front door carries the words people search for, and describes itself to a search engine', () => {
    const html = read('web/index.html');
    const description = html.match(/<meta name="description" content="([^"]+)">/)![1];
    for (const words of ['white elephant', 'Yankee swap', 'Dirty Santa', 'gift exchange', 'party game']) expect(description.toLowerCase(), words).toContain(words.toLowerCase());
    expect(description.length).toBeLessThanOrEqual(300);
    const body = html.slice(html.indexOf('<body'));
    expect(body.toLowerCase()).toContain('white elephant');
    const ld = JSON.parse(html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/)![1]);
    expect(ld).toMatchObject({ '@type': 'WebApplication', name: 'YuleDuel', url: `${SITE}/`, offers: { price: '0' } });
    expect(html.match(/<script(?![^>]*src=)/g)).toHaveLength(1);   // that block and no other inline script
  });
  it('the deploy sends www to the one address', () => {
    expect(read('fly.toml')).toMatch(/JB_CANONICAL_HOST = "yuleduel\.com"/);
  });
});

describe('what AI assistants and IndexNow read', () => {
  it('llms.txt names every public page by its one address, and nothing that is not public', () => {
    const txt = read('web/public/llms.txt');
    expect(txt.startsWith('# YuleDuel\n')).toBe(true);
    const linked = [...txt.matchAll(/\]\((https:\/\/[^)]+)\)/g)].map((m) => m[1]).sort();
    expect(linked).toEqual(Object.values(PUBLIC).map((p) => SITE + p).sort());
    expect(txt).not.toMatch(/tv\.html|\/api\/|—/);
  });
  it('the IndexNow key file is named by its key, and the ping sends the sitemap', () => {
    const { readdirSync } = require('node:fs') as typeof import('node:fs');
    const keys = readdirSync(resolve(ROOT, 'web/public')).filter((f) => /^[0-9a-f]{32}\.txt$/.test(f));
    expect(keys).toHaveLength(1);
    expect(read(`web/public/${keys[0]}`)).toBe(keys[0].slice(0, -4));
    expect(read('tools/indexnow.mjs')).toContain("sitemap.xml");
  });
});

describe('the guides: the rules of a gift exchange by the name people search for', () => {
  const GUIDES = ['white-elephant', 'yankee-swap', 'dirty-santa', 'virtual-gift-exchange'];
  const band = (h: string) => h.match(/<section class="pg-film-next pg-guide-band"[\s\S]*?<\/section>/)![0];
  it.each(GUIDES)('%s.html is a guide and not a second front door: one heading, the game in one band that leads home', (g) => {
    const html = read(`web/public/${g}.html`);
    expect(html.match(/<h1[ >]/g)).toHaveLength(1);
    expect(band(html)).toContain('href="/"');
    // (the site's own menu has Host a gift exchange, as on every page: it is the page itself that makes no second pitch)
    expect(html.slice(html.indexOf('<main'), html.indexOf('</main>'))).not.toMatch(/href="\/host\.html"|href="\/duel\.html"|pg-note/);
    for (const other of GUIDES.filter((o) => o !== g)) expect(html).toContain(`href="${other}.html"`);
    // the game is named in the band (and its title and footer); only the video-call guide says more
    const body = html.slice(html.indexOf('<main'), html.indexOf('<section class="pg-film-next'));
    if (g === 'virtual-gift-exchange') expect(body).toContain('YuleDuel'); else expect(body).not.toContain('YuleDuel');
  });
  it('the band says the same thing on every guide', () => {
    const bands = GUIDES.map((g) => band(read(`web/public/${g}.html`)));
    expect(new Set(bands).size).toBe(1);
  });
  it('the landing page lists them under Guides', () => {
    const foot = read('web/index.html').match(/<nav class="hm-foot-guides"[\s\S]*?<\/nav>/)![0];
    for (const g of GUIDES) expect(foot).toContain(`href="/${g}.html"`);
  });
  it('the written pages are what the generator holds', () => {
    const src = read('tools/site/guides.py');
    for (const g of GUIDES) expect(src).toContain(`'${g}.html'`);
    expect(read('web/public/dirty-santa.html')).toContain('Three steals and it is dead');
  });
});

describe('one menu on every page', () => {
  const PAGES = ['web/public/rules.html', 'web/public/quick-reference.html', 'web/public/play-anywhere.html', 'web/public/watch.html', 'web/public/privacy.html', 'web/public/terms.html',
    'web/contact.html', 'web/404.html', 'web/public/white-elephant.html', 'web/public/yankee-swap.html', 'web/public/dirty-santa.html', 'web/public/virtual-gift-exchange.html'];
  const menu = (html: string) => [...html.match(/<nav class="pg-links"[\s\S]*?<\/nav>/)![0].matchAll(/<a [^>]*>([^<]+)<\/a>/g)].map((m) => m[1]);
  const LABELS = ['How it works', 'The games', 'Play anywhere', 'Rules', 'Watch', 'Join', 'Host a gift exchange'];
  it('the landing page and every other page list the same things in the same order', () => {
    expect(menu(read('web/index.html'))).toEqual(LABELS);
    for (const f of PAGES) expect(menu(read(f)), f).toEqual(LABELS);
  });
  it.each(PAGES)('%s: the logo goes home, and the menu reaches the landing page, Join and Host', (f) => {
    const html = read(f);
    expect(html).toMatch(/<a class="pg-home" href="\/">/);
    const nav = html.match(/<nav class="pg-links"[\s\S]*?<\/nav>/)![0];
    for (const href of ['/#how', '/#games', '/#anywhere', '/rules.html', '/watch.html', '/join', '/host.html']) expect(nav).toContain(`href="${href}"`);
  });
  it('the screens with no menu have a way home: Setup, Try a Duel and a cup, and the join screen', () => {
    for (const f of ['web/src/host/Setup.tsx', 'web/src/practice/main.tsx', 'web/src/player/App.tsx']) expect(read(f)).toMatch(/href="\/" data-testid="home-link"/);
  });
});
