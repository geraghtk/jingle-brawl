// The site pages' vertical rhythm, measured: every page at four widths is photographed whole, and the gaps are
// printed: the space above and below each band's content, the space between bands' content, and the gaps
// between the children of every card. Needs `npm run dev`.
//   node tools/shots/site-rhythm.mjs <outDir> [--only landing,quick]
import { chromium } from '@playwright/test';
import { mkdirSync, writeFileSync } from 'node:fs';

const args = process.argv.slice(2);
const out = args.find((a) => !a.startsWith('--'));
if (!out) { console.error('usage: site-rhythm.mjs <outDir> [--only a,b]'); process.exit(2); }
const only = args.includes('--only') ? args[args.indexOf('--only') + 1].split(',') : null;
const BASE = process.env.SITE_BASE || 'http://localhost:5173';
const PAGES = { landing: '/', rules: '/rules.html', quick: '/quick-reference.html', anywhere: '/play-anywhere.html', privacy: '/privacy.html', terms: '/terms.html', contact: '/contact.html', missing: '/no/such/page' };
const WIDTHS = [390, 768, 1024, 1440];
mkdirSync(out, { recursive: true });

/** Runs in the page: bands (sections of main, the header and footer) and cards, with the gaps inside them. */
function measure() {
  const vis = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.position !== 'absolute' && s.position !== 'fixed'; };
  const y = (n) => Math.round(n + scrollY);
  const name = (e) => (e.id ? `#${e.id}` : '') + (e.className && typeof e.className === 'string' ? '.' + e.className.trim().split(/\s+/).slice(0, 2).join('.') : '') || e.tagName.toLowerCase();
  // the content box of a band: the union of its text and pictures, not its padding
  const content = (band) => {
    let top = Infinity, bottom = -Infinity;
    for (const e of band.querySelectorAll('h1,h2,h3,h4,p,li,img,table,button,a.btn,input,figure,dt,dd,blockquote,label')) {
      if (!vis(e) || e.closest('[aria-hidden="true"]')) continue;
      const r = e.getBoundingClientRect();
      top = Math.min(top, r.top); bottom = Math.max(bottom, r.bottom);
    }
    return top === Infinity ? null : { top: y(top), bottom: y(bottom) };
  };
  const main = document.querySelector('main') || document.body;
  let bands = [...main.children].filter((e) => vis(e) && /^(SECTION|DIV|ARTICLE|HEADER)$/.test(e.tagName));
  if (bands.length === 1) bands = [...bands[0].children].filter(vis);   // a page that is one wrapper: its sections
  const hero = document.querySelector('.pg-hero');
  if (hero && !main.contains(hero)) bands.unshift(hero);
  const rows = [];
  let prev = null;
  for (const b of bands) {
    const r = b.getBoundingClientRect(); const c = content(b);
    if (!c) continue;
    rows.push({ band: name(b), top: y(r.top), height: Math.round(r.height), above: c.top - y(r.top), below: y(r.bottom) - c.bottom, fromPrev: prev ? c.top - prev.bottom : null, bg: getComputedStyle(b).backgroundColor });
    prev = c;
  }
  const cards = [];
  for (const card of document.querySelectorAll('.card, .hm-way, .hm-where, .hm-quote')) {
    if (!vis(card)) continue;
    const kids = [...card.children].filter(vis);
    const cr = card.getBoundingClientRect();
    const gaps = [];
    for (let i = 1; i < kids.length; i++) gaps.push(`${kids[i - 1].tagName.toLowerCase()}>${kids[i].tagName.toLowerCase()} ${Math.round(kids[i].getBoundingClientRect().top - kids[i - 1].getBoundingClientRect().bottom)}`);
    const first = kids[0]?.getBoundingClientRect(), last = kids[kids.length - 1]?.getBoundingClientRect();
    cards.push({ card: (card.querySelector('h2,h3')?.textContent || name(card)).trim().slice(0, 28), x: Math.round(cr.left), top: y(cr.top), bottom: y(cr.bottom), padTop: first ? Math.round(first.top - cr.top) : 0, padBottom: last ? Math.round(cr.bottom - last.bottom) : 0, gaps: gaps.join(', ') });
  }
  return { rows, cards, height: document.documentElement.scrollHeight, overflowX: document.documentElement.scrollWidth - innerWidth };
}

const browser = await chromium.launch();
let report = '';
for (const [key, path] of Object.entries(PAGES)) {
  if (only && !only.includes(key)) continue;
  for (const w of WIDTHS) {
    const ctx = await browser.newContext({ viewport: { width: w, height: w < 500 ? 844 : 900 } });
    await ctx.addInitScript(() => { try { localStorage.setItem('jb_notice', '999'); } catch { /* it shows */ } });
    const page = await ctx.newPage();
    await page.goto(BASE + path, { waitUntil: 'networkidle' });
    await page.evaluate(async () => { for (let s = 0; s < document.documentElement.scrollHeight; s += 600) { scrollTo(0, s); await new Promise((r) => setTimeout(r, 40)); } scrollTo(0, 0); });
    await page.waitForTimeout(300);
    const m = await page.evaluate(measure);
    await page.screenshot({ path: `${out}/${key}-${w}.png`, fullPage: true });
    report += `\n## ${key} at ${w} (page ${m.height} px tall${m.overflowX > 0 ? `, SIDEWAYS SCROLL ${m.overflowX}` : ''})\n`;
    report += 'band | above | below | from the band before\n';
    for (const r of m.rows) report += `${r.band} | ${r.above} | ${r.below} | ${r.fromPrev ?? ''}\n`;
    if (m.cards.length && (key === 'quick' || w === 1440 || w === 390)) {
      report += 'card | x | top..bottom | pad top/bottom | gaps between children\n';
      for (const c of m.cards) report += `${c.card} | ${c.x} | ${c.top}..${c.bottom} | ${c.padTop}/${c.padBottom} | ${c.gaps}\n`;
    }
    await ctx.close();
  }
}
// the quick card as it prints
if (!only || only.includes('quick')) {
  const page = await browser.newPage();
  await page.goto(BASE + PAGES.quick, { waitUntil: 'networkidle' });
  await page.pdf({ path: `${out}/quick-print.pdf`, format: 'A4', printBackground: true });
  await page.emulateMedia({ media: 'print' });
  await page.setViewportSize({ width: 794, height: 1123 });
  await page.screenshot({ path: `${out}/quick-print.png`, fullPage: true });
}
await browser.close();
writeFileSync(`${out}/rhythm.md`, report);
console.log(report);
