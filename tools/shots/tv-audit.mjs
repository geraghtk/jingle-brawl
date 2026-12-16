// A layout audit of the TV screen: plays one real game against `npm run dev` and, at each scene, photographs
// the TV at six window sizes and measures overlaps, clipped text, things off the stage, the phase badge's
// offset and the font sizes of the name rows.
//   node tools/shots/tv-audit.mjs <outDir> [--players 7] [--chips] [--lab full|brief|none]
// Writes <outDir>/<scene>-<W>x<H>.png and <outDir>/report.json (one record per scene and size).
import { chromium } from '@playwright/test';
import { createRequire } from 'node:module';
const { fillSetup } = createRequire(import.meta.url)('../../e2e/setup-form.js');
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : d);
const out = args.find((a) => !a.startsWith('--') && a !== opt('players') && a !== opt('lab')) || 'tv-audit';
const N = Number(opt('players', 7));
const CHIPS = args.includes('--chips');
const LAB = opt('lab', 'full');
const BASE = opt('base', 'http://localhost:5173'), DEBUG = opt('debug', 'http://127.0.0.1:8787');
const VPS = [[1366, 650], [1536, 730], [1920, 940], [1280, 720], [1920, 1080], [1024, 768]];
const ALL = ['Alice', 'Bob', 'Bartholomew-Alexander', 'Christopher', 'Dee', 'Eli', 'Fay', 'Gus', 'Hana', 'Ivo', 'Jo', 'Kai', 'Lu', 'Max', 'Nia'];
const NAMES = ALL.slice(0, N);
const LONG_GIFT = 'An Enormous Inflatable Reindeer Lawn Orn';   // 40 characters
mkdirSync(out, { recursive: true });

// ---------- the measurement, run inside the TV page ----------
function measureInPage() {
  const vw = innerWidth, vh = innerHeight;
  const gcs = (e) => getComputedStyle(e);
  const opCache = new Map();
  const effOp = (e) => { if (!e || e.nodeType !== 1) return 1; if (opCache.has(e)) return opCache.get(e); const v = (parseFloat(gcs(e).opacity) || 0) * effOp(e.parentElement); opCache.set(e, v); return v; };
  const hidden = (e) => { const s = gcs(e); return s.display === 'none' || s.visibility === 'hidden' || effOp(e) < 0.05; };
  const shown = (e) => !!e && !hidden(e) && e.getBoundingClientRect().width > 20;
  const covers = (e) => { const r = e.getBoundingClientRect(); return r.width * r.height >= 0.85 * vw * vh; };
  const cands = [['ceremony', '[data-testid=arena-ceremony]'], ['verdict', '#duel-verdict'], ['briefing', '[data-testid=arena-briefing]'], ['arena', '.arena-full'], ['duel', '#duel-modal-overlay.active']];
  let layer = 'stage', overlay = null;
  for (const [name, sel] of cands) { const e = [...document.querySelectorAll(sel)].find(shown); if (e) { layer = name; overlay = e; break; } }
  const stageEl = document.querySelector('#tv-stage .tvs-pic') || document.querySelector('.tv-screen > *');
  const sr = stageEl ? stageEl.getBoundingClientRect() : { left: 0, top: 0, right: vw, bottom: vh, width: vw, height: vh };
  const stage = { left: +sr.left.toFixed(1), top: +sr.top.toFixed(1), right: +sr.right.toFixed(1), bottom: +sr.bottom.toFixed(1), w: +sr.width.toFixed(1), h: +sr.height.toFixed(1) };
  const roots = [];
  if (overlay && covers(overlay)) roots.push(overlay);
  else { roots.push(document.querySelector('#tv-stage') || document.body); if (overlay) roots.push(overlay); }
  const mascots = [...document.querySelectorAll('.mascot')].filter(shown);
  mascots.forEach((m) => roots.push(m));
  const stop = new Set(roots);
  const set = new Set();
  roots.forEach((r) => { set.add(r); r.querySelectorAll('*').forEach((e) => set.add(e)); });

  const desc = (n) => n.tagName.toLowerCase() + (n.id ? '#' + n.id : '') + [...n.classList].slice(0, 2).map((c) => '.' + c).join('');
  const path = (e) => { const p = []; let n = e; for (let i = 0; i < 3 && n && n !== document.body; i++) { p.unshift(desc(n)); n = n.parentElement; } return p.join(' > '); };
  const txt = (e, k = 40) => ((e.tagName === 'IMG' ? e.alt || e.getAttribute('src') || '' : e.textContent) || '').replace(/\s+/g, ' ').trim().slice(0, k);
  const ownText = (e) => [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
  const transparent = (c) => !c || c === 'transparent' || /rgba\(\s*\d+,\s*\d+,\s*\d+,\s*0\s*\)/.test(c);
  const isBox = (e, s) => {
    const t = e.tagName.toLowerCase();
    if (t === 'img' || t === 'svg' || t === 'canvas' || t === 'video') return true;
    if (!transparent(s.backgroundColor) || s.backgroundImage !== 'none') return true;
    return ['Top', 'Right', 'Bottom', 'Left'].some((d) => parseFloat(s['border' + d + 'Width']) > 0 && s['border' + d + 'Style'] !== 'none' && !transparent(s['border' + d + 'Color']));
  };
  const clip = (e, r) => {
    let a = e.parentElement;
    while (a && !stop.has(a) && a !== document.body) {
      const s = gcs(a);
      if (s.overflowX !== 'visible' || s.overflowY !== 'visible') {
        const b = a.getBoundingClientRect();
        if (s.overflowX !== 'visible') r = { ...r, left: Math.max(r.left, b.left), right: Math.min(r.right, b.right) };
        if (s.overflowY !== 'visible') r = { ...r, top: Math.max(r.top, b.top), bottom: Math.min(r.bottom, b.bottom) };
      }
      a = a.parentElement;
    }
    return r;
  };
  const items = [];
  for (const e of set) {
    const tg = e.tagName.toLowerCase();
    if (['script', 'style', 'br', 'head', 'html', 'body', 'title', 'meta', 'link'].includes(tg)) continue;
    if (e.closest('svg') && e.closest('svg') !== e) continue;
    const s = gcs(e);
    if (hidden(e)) continue;
    const box = isBox(e, s), own = ownText(e);
    if (!box && !own) continue;
    let r;
    if (box || !own) { const b = e.getBoundingClientRect(); r = { left: b.left, top: b.top, right: b.right, bottom: b.bottom }; }
    else {
      const rg = document.createRange(); let l = 1e9, t = 1e9, rr = -1e9, bb = -1e9;
      for (const n of e.childNodes) if (n.nodeType === 3 && n.textContent.trim()) { rg.selectNodeContents(n); for (const q of rg.getClientRects()) { if (q.width < 1) continue; l = Math.min(l, q.left); t = Math.min(t, q.top); rr = Math.max(rr, q.right); bb = Math.max(bb, q.bottom); } }
      if (l > rr) continue;
      r = { left: l, top: t, right: rr, bottom: bb };
    }
    r = clip(e, r);
    const w = r.right - r.left, h = r.bottom - r.top;
    if (w < 2 || h < 2) continue;
    if (box && !own && w * h >= 0.6 * vw * vh) continue;   // a backdrop
    items.push({ e, r, w, h, a: w * h, own, box });
  }
  const R = (r) => [Math.round(r.left), Math.round(r.top), Math.round(r.right - r.left), Math.round(r.bottom - r.top)];
  const tagOf = (e) => { const c = e.closest('[class*=sticker],[class*=badge],[class*=halftone]'); if (!c) return null; const cl = String(c.className); return /sticker/.test(cl) ? 'sticker' : /badge/.test(cl) ? 'badge' : 'halftone'; };

  // 1. overlaps
  const overlaps = [], seen = new Set();
  for (let i = 0; i < items.length; i++) for (let j = i + 1; j < items.length; j++) {
    const A = items[i], B = items[j];
    const ow = Math.min(A.r.right, B.r.right) - Math.max(A.r.left, B.r.left), oh = Math.min(A.r.bottom, B.r.bottom) - Math.max(A.r.top, B.r.top);
    if (ow <= 6 || oh <= 6) continue;
    if (A.e.contains(B.e) || B.e.contains(A.e)) continue;
    // the duel wheel sits over the two corners by design (ui/tvstage.css): the corners' coloured ground runs under
    // its disc, so a corner or its halftone is not a clash, and what a corner holds is measured against the
    // wheel's circle (the rim: 100 of the picture's 208 across, the hub 111 down it), not against its box
    const wheelOf = (x) => (x.e.closest('#duel-modal-overlay .duel-wheel') ? x.e.closest('.duel-wheel').querySelector('svg') : null);
    const wa = wheelOf(A), wb = wheelOf(B);
    if ((wa && !wb) || (wb && !wa)) {
      const other = wa ? B : A, svg = (wa || wb).getBoundingClientRect();
      if (other.e.matches('.duel-corner, .corner-halftone')) continue;
      if (other.e.closest('.duel-corner')) {
        const cx = svg.left + svg.width / 2, cy = svg.top + svg.width * 111 / 208, rad = svg.width * 100 / 208;
        const nx = Math.max(other.r.left, Math.min(cx, other.r.right)), ny = Math.max(other.r.top, Math.min(cy, other.r.bottom));
        if (Math.hypot(nx - cx, ny - cy) >= rad) continue;
      }
    }
    let lca = A.e.parentElement; while (lca && !lca.contains(B.e)) lca = lca.parentElement;
    if (lca) { const lr = lca.getBoundingClientRect(); if (lr.width * lr.height < 1.3 * Math.max(A.a, B.a)) continue; }
    const pa = path(A.e), pb = path(B.e), ta = txt(A.e), tb = txt(B.e);
    const key = `${pa}|${ta}|${pb}|${tb}`;
    if (seen.has(key)) continue; seen.add(key);
    const tag = tagOf(A.e) || tagOf(B.e);
    overlaps.push({ a: { path: pa, text: ta, rect: R(A.r) }, b: { path: pb, text: tb, rect: R(B.r) }, ow: Math.round(ow), oh: Math.round(oh), area: Math.round(ow * oh), tag });
  }
  overlaps.sort((x, y) => y.area - x.area);

  // 2. clipped text
  const clipped = [], cseen = new Set();
  for (const e of set) {
    if (e.closest('svg') || hidden(e)) continue;
    const s = gcs(e);
    const hid = (v) => v === 'hidden' || v === 'clip';
    const ell = s.textOverflow === 'ellipsis';
    const clamp = s.webkitLineClamp && s.webkitLineClamp !== 'none';
    const cw = e.clientWidth, ch = e.clientHeight;
    if (!cw || !ch) continue;
    const xw = e.scrollWidth > cw + 1 && (hid(s.overflowX) || ell), yh = e.scrollHeight > ch + 1 && (hid(s.overflowY) || clamp);
    if (!xw && !yh) continue;
    const t = (e.textContent || '').replace(/\s+/g, ' ').trim();
    if (!t) continue;
    const key = path(e) + '|' + t;
    if (cseen.has(key)) continue; cseen.add(key);
    clipped.push({ path: path(e), text: t.slice(0, 120), scroll: [e.scrollWidth, e.scrollHeight], client: [cw, ch], ownText: ownText(e), clamp: !!clamp, ellipsis: ell });
  }

  // 3. off the stage / off the screen
  const offs = [];
  const eps = 2;
  for (const it of items) {
    if (stop.has(it.e)) continue;
    const r = it.r;
    const inVp = r.left >= -1 && r.top >= -1 && r.right <= vw + 1 && r.bottom <= vh + 1;
    const inStage = r.left >= sr.left - eps && r.top >= sr.top - eps && r.right <= sr.right + eps && r.bottom <= sr.bottom + eps;
    if (inVp && inStage) continue;
    if (it.w >= 0.9 * vw && it.h >= 0.9 * vh) continue;
    offs.push({ it, where: !inVp ? 'viewport' : 'stage' });
  }
  const offSet = new Set(offs.map((o) => o.it.e));
  const offstage = offs.filter((o) => { let a = o.it.e.parentElement; while (a) { if (offSet.has(a)) return false; a = a.parentElement; } return true; })
    .slice(0, 30).map((o) => ({ path: path(o.it.e), text: txt(o.it.e), rect: R(o.it.r), where: o.where, tag: tagOf(o.it.e) }));

  // 4. the badge
  const bd = document.querySelector('#phase-badge');
  let badge = null;
  if (bd) { const b = bd.getBoundingClientRect(); badge = +(((b.left + b.right) / 2) - ((sr.left + sr.right) / 2)).toFixed(1); }

  // 5. font sizes of the name rows
  const sizes = (sel) => { const m = {}; document.querySelectorAll(sel).forEach((e) => { if (hidden(e) || e.getBoundingClientRect().width < 2) return; const f = parseFloat(gcs(e).fontSize).toFixed(1); m[f] = (m[f] || 0) + 1; }); return m; };
  const rowFonts = {
    rail: sizes('#players-grid .tvs-seat-name'), reveal: sizes('.tvs-col-name'), votes: sizes('.vote-seat-name'), lobby: sizes('.tvs-roster-name'),
    bidding: sizes('.tvs-bidder-name'), corners: sizes('.corner-name, .corner-name > *'), scores: sizes('.tvs-score-name'),
  };


  // 6. alignment: tiles side by side in one row (the same kind of tile) whose matching parts sit at different heights,
  // e.g. one name wrapping onto two lines and pushing its avatar up (Kevin, 2026-11-24: "the sort of things a detailed
  // sweep should find")
  const misaligned = [];
  const tileKey = (e) => `${e.tagName}.${[...e.classList].filter((c) => !/^(on|in|has|top|runner|shown|ready|away|me|win|out|mo-.*)$/.test(c)).sort().join('.')}`;
  const partKey = (e) => `${e.tagName}.${[...e.classList].filter((c) => !/^(on|in|has|top|tight|shown|mo-.*)$/.test(c)).sort().join('.')}`;
  const seenRows = new Set();
  document.querySelectorAll('body *').forEach((parent) => {
    const kids = [...parent.children].filter((k) => { const r = k.getBoundingClientRect(); return r.width > 8 && r.height > 8 && !hidden(k); });
    if (kids.length < 2) return;
    const byKey = new Map();
    for (const k of kids) { const key = tileKey(k); if (!byKey.has(key)) byKey.set(key, []); byKey.get(key).push(k); }
    for (const [key, tiles] of byKey) {
      if (tiles.length < 2 || key.endsWith('.')) continue;
      const rows = new Map();
      for (const t of tiles) { const r = t.getBoundingClientRect(); const top = Math.round(r.top / 3) * 3; if (!rows.has(top)) rows.set(top, []); rows.get(top).push(t); }
      for (const row of rows.values()) {
        if (row.length < 2) continue;
        const heights = row.map((t) => Math.round(t.getBoundingClientRect().height));
        if (Math.max(...heights) - Math.min(...heights) > 2) continue;   // (tiles of different sizes are not one row of the same thing)
        const parts = new Map();
        row.forEach((t, i) => {
          const tr = t.getBoundingClientRect();
          t.querySelectorAll('*').forEach((d) => {
            const r = d.getBoundingClientRect();
            if (r.width < 4 || r.height < 4 || hidden(d) || !d.classList.length) return;
            const pk = partKey(d);
            if (!parts.has(pk)) parts.set(pk, new Map());
            const m = parts.get(pk);
            if (!m.has(i)) m.set(i, { top: Math.round(r.top - tr.top), h: Math.round(r.height), bottom: Math.round(tr.bottom - r.bottom), text: (d.textContent || '').trim().slice(0, 24) });
          });
        });
        for (const [pk, m] of parts) {
          if (m.size < row.length) continue;
          const vals = [...m.values()];
          const hs = vals.map((v) => v.h);
          if (Math.max(...hs) - Math.min(...hs) > 2) continue;   // (parts of different sizes, e.g. bars of a chart, are meant to differ: the same part at different heights is what is out of line)
          const tops = vals.map((v) => v.top);
          const spread = Math.max(...tops) - Math.min(...tops);
          if (spread <= 2) continue;
          const id = `${path(parent)}|${key}|${pk}`;
          if (seenRows.has(id)) continue;
          seenRows.add(id);
          misaligned.push({ row: path(parent), tile: key, part: pk, spread, tops, texts: vals.map((v) => v.text) });
        }
      }
    }
  });
  misaligned.sort((a, b) => b.spread - a.spread);

  return {
    layer, mascot: mascots.length, stage, vp: [vw, vh], overlaps: overlaps.slice(0, 40), clipped, offstage, badge, rowFonts, misaligned: misaligned.slice(0, 30),
    scroll: { sw: document.documentElement.scrollWidth, sh: document.documentElement.scrollHeight, vw, vh },
    dataScene: document.querySelector('#tv-stage')?.getAttribute('data-scene') || null,
  };
}

// ---------- plumbing ----------
const records = [];
const flush = () => writeFileSync(join(out, 'report.json'), JSON.stringify(records, null, 1));
const skipped = [];
const dget = async (room, p = '') => (await fetch(`${DEBUG}/debug/rooms/${room}${p ? '/' + p : ''}`)).json();
const dpatch = async (room, u) => { const r = await fetch(`${DEBUG}/debug/rooms/${room}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(u) }); if (!r.ok) throw new Error('patch ' + r.status); };
const until = async (fn, ms = 15000, step = 200) => { const t0 = Date.now(); for (;;) { const v = await fn(); if (v) return v; if (Date.now() - t0 > ms) return null; await new Promise((r) => setTimeout(r, step)); } };

const browser = await chromium.launch();
let tv = null;
const tvErrors = [];
async function newTv(room) {
  if (!tv) {
    tv = await (await browser.newContext({ viewport: { width: 1366, height: 650 } })).newPage();
    tv.on('pageerror', (e) => tvErrors.push(e.message));
  }
  await tv.goto(`${BASE}/tv.html?room=${room}`);
}
async function cap(scene, { vps = VPS, note } = {}) {
  for (const [w, h] of vps) {
    await tv.setViewportSize({ width: w, height: h });
    await tv.waitForTimeout(700);
    await tv.screenshot({ path: join(out, `${scene}-${w}x${h}.png`) });
    const m = await tv.evaluate(measureInPage);
    records.push({ scene, size: `${w}x${h}`, note: note || null, ...m });
  }
  flush();
  console.log('captured', scene, `(${records[records.length - 1].layer})`);
}
async function tryMascot(label, ms = 4500) {
  const ok = !!(await until(() => tv.evaluate(() => [...document.querySelectorAll('.mascot')].some((m) => m.getBoundingClientRect().width > 20 && parseFloat(getComputedStyle(m).opacity) > 0.5)), ms, 150));
  if (ok) await cap(label); else skipped.push(`${label} (no mascot showed within ${ms} ms)`);
}
async function createHost(settings = {}) {
  const host = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  host.on('pageerror', (e) => console.log('HOST ERROR', e.message));
  await host.goto(`${BASE}/host.html`);
  await fillSetup(host, settings);
  for (const step of ['where', 'games', 'rules']) { const t = host.getByTestId(`setup-tab-${step}`); if (await t.count()) await t.click(); }   // (Setup's three steps, in order: the game can be made once the last is seen)
  await host.getByRole('button', { name: /Create New Game/i }).click();
  await host.waitForSelector('#game-screen', { state: 'visible' });
  const room = (await host.locator('#room-code-display').textContent()).trim();
  return { host, room };
}
async function joinPhones(room, names) {
  const pages = {};
  await Promise.all(names.map(async (name, i) => {
    const page = await (await browser.newContext({ viewport: { width: 390, height: 844 } })).newPage();
    page.on('pageerror', (e) => console.log('PHONE ERROR', name, e.message));
    await page.goto(`${BASE}/player.html?room=${room}&testId=${i + 1}&name=${name}`);
    await page.getByRole('button', { name: /Join Game/i }).click();
    await page.waitForSelector('#game-screen', { state: 'visible' });
    pages[name] = page;
  }));
  return pages;
}
async function bid(page, amount) {
  const panel = page.locator('#bid-panel');
  await panel.waitFor({ state: 'visible', timeout: 10000 });
  if (amount === 0) await panel.getByRole('button', { name: 'Pass', exact: true }).click();
  else await panel.getByRole('button', { name: String(amount), exact: true }).click();
  await panel.getByTestId('seal-bid').click();
}
// The room reveals by itself a moment after the last bid (2026-11-27); press Reveal only if it has not yet.
async function revealNow(host) {
  const b = host.getByTestId('reveal-bids');
  if (await b.isVisible().catch(() => false)) await b.click().catch(() => {});
}
async function draw(host, room, gift) {
  await host.getByTestId('draw').click();
  await host.getByTestId('gift-name').fill(gift);
  await host.getByTestId('gift-submit').click();
  return until(async () => { const t = await dget(room, 'currentTurn'); return t?.phase === 'bidding' ? t : null; });
}
const idsByName = async (room) => { const p = (await dget(room, 'players')) || {}; const m = {}; for (const [id, v] of Object.entries(p)) m[v.name] = id; return m; };
const nameById = (ids) => Object.fromEntries(Object.entries(ids).map(([n, i]) => [i, n]));

// ---------- the Game Lab: instructions, countdown, stage, ceremony over the stage ----------
async function runLab(full) {
  const { host, room } = await createHost({});
  await newTv(room);
  const human = 'Bartholomew-Alexander';
  const pages = await joinPhones(room, [human]);
  await host.getByTestId('lab-open').click();
  for (let i = 0; i < 4; i++) { await host.getByTestId('lab-add-bot').click(); await host.waitForTimeout(250); }
  const games = full ? ['pass_the_gremlin', 'elf_tower_wars'] : ['pass_the_gremlin', 'elf_tower_wars'];
  for (let gi = 0; gi < games.length; gi++) {
    const g = games[gi], short = g === 'pass_the_gremlin' ? 'gremlin' : 'towers';
    if (gi > 0) await host.getByTestId('lab-open').click();
    await host.getByTestId('lab-game').selectOption(g);
    if (await host.getByTestId('lab-duelist-0').count()) {
      const opts = await host.getByTestId('lab-duelist-0').locator('option').evaluateAll((os) => os.map((o) => o.value));
      await host.getByTestId('lab-duelist-0').selectOption(opts[1]);
      await host.getByTestId('lab-duelist-1').selectOption(opts[2]);
    }
    await host.getByTestId('lab-start').click();
    const brief = tv.getByTestId('arena-briefing').first();
    if (!(await brief.waitFor({ timeout: 8000 }).then(() => true, () => false))) { skipped.push(`lab-${short}-briefing (never appeared)`); continue; }
    await tv.waitForTimeout(500);
    await cap(`lab-${short}-briefing`);
    if (full) {
      await pages[human].getByTestId('briefing-ready').click({ timeout: 5000 }).catch(() => skipped.push(`lab-${short}: phone ready button`));
      const c = await tv.getByTestId('briefing-count').first().waitFor({ state: 'visible', timeout: 6000 }).then(() => true, () => false);
      if (c) await cap(`lab-${short}-countdown`, { vps: [VPS[0]], note: 'only the first size (the count runs out)' }); else skipped.push(`lab-${short}-countdown (not seen)`);
      await tv.getByTestId('arena-briefing').first().waitFor({ state: 'detached', timeout: 15000 }).catch(() => {});
      await tv.waitForTimeout(4000);
      await cap(`lab-${short}-stage`);
      const ok = await tv.getByTestId('arena-ceremony').first().waitFor({ state: 'visible', timeout: g === 'pass_the_gremlin' ? 120000 : 150000 }).then(() => true, () => false);
      if (ok) { await tv.waitForTimeout(2500); await cap(`lab-${short}-ceremony`); } else skipped.push(`lab-${short}-ceremony (no result within the wait)`);
    }
    // back to the lobby
    await host.getByTestId('lab-end').click({ timeout: 5000 }).catch(() => skipped.push(`lab-${short}: could not end the lab`));
    await host.waitForTimeout(1500);
  }
}

// ---------- the main game ----------
async function runMain() {
  // (auto-draw off: the host draws, so the between-turns scene stays up to be photographed; the naming scene is shot by hand)
  const settings = { 'vote-window': '30', 'duel-pick': 'wheel', 'phone-games': 'none', 'ready-check': 'off', 'practice-round': 'off', 'auto-draw': 'off', ...(CHIPS ? { 'public-chips': true } : {}) };
  const { host, room } = await createHost(settings);
  console.log('room', room);
  await newTv(room);
  await tv.locator('#room-code-display').waitFor();
  await cap('lobby-empty');
  const pages = await joinPhones(room, NAMES);
  await tv.locator('#lobby-roster-list .roster-row').nth(N - 1).waitFor({ timeout: 15000 });
  await cap('lobby-full');
  await host.getByRole('button', { name: /Start Game/i }).click();
  await until(async () => (await dget(room, 'phase')) === 'main');
  await tryMascot('mascot-at-start', 2500);
  await cap('between-first');

  const ids = await idsByName(room), byId = nameById(ids);
  const order = (opener) => NAMES.filter((n) => n !== opener).sort((a, b) => (b === 'Bartholomew-Alexander') - (a === 'Bartholomew-Alexander') || (b === 'Christopher') - (a === 'Christopher'));

  // ---- turn 1: a clear winner, fight, duel, verdict
  let t = await draw(host, room, LONG_GIFT);
  const gift1 = t.giftId, opener1 = byId[t.openerId];
  await tryMascot('mascot-after-draw');
  await cap('bidding-none');
  const bidders = order(opener1);
  await bid(pages[bidders[0]], 3); await bid(pages[bidders[1]], 2);
  await tv.waitForTimeout(400);
  await cap('bidding-some');
  for (const n of bidders.slice(2)) await bid(pages[n], 0);
  await tv.waitForTimeout(400);
  await cap('bidding-all');
  await revealNow(host);
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'reveal');
  await tv.waitForTimeout(3500);
  await cap('reveal-clear');
  await tryMascot('mascot-after-reveal');
  await pages[opener1].getByRole('button', { name: /Fight/i }).first().click();
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'duel_pending');
  await cap('duel-pending');
  for (const pg of Object.values(pages)) { const b = pg.getByTestId('duel-ready'); if (await b.isVisible().catch(() => false)) await b.click(); }   // the duellists' Ready starts it
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'duel');
  await tv.waitForTimeout(300);
  await cap('duel-picking', { note: 'right after the duel opens: the wheel / the duel pick' });
  const gate = await tv.locator('#duel-modal-overlay .vote-gate').first().waitFor({ state: 'visible', timeout: 40000 }).then(() => true, () => false);
  const turn = await dget(room, 'currentTurn');
  const winnerName = bidders[0], winnerId = ids[winnerName];
  if (gate) {
    const duelists = new Set([turn.challengerId, turn.defenderId]);
    const voters = Object.values(ids).filter((i) => !duelists.has(i));
    const patch = {};
    voters.slice(0, Math.ceil(voters.length / 2)).forEach((v) => { patch[`currentTurn/duelVotes/${v}`] = { votedFor: turn.challengerId, at: Date.now() }; });
    await dpatch(room, patch);
    await tv.waitForTimeout(400);
    await cap('duel-votes', { note: 'the table calling it, about half the votes in' });
  } else skipped.push('duel-votes (the vote panel never showed)');
  // close the table's call: the console's button when it is there, else straight in the room (the button is only up
  // once the vote has opened, a moment after the wheel has landed and held)
  await host.getByTestId('close-voting').click({ timeout: 9000 }).catch(() => dpatch(room, { 'currentTurn/voteClosed': true }));
  await tv.waitForTimeout(600);
  await cap('duel-called', { note: 'voting closed' });
  await host.getByTestId(`modal-winner-${winnerId}`).click({ timeout: 8000 });
  await tv.locator('#duel-verdict').waitFor({ state: 'visible', timeout: 8000 }).catch(() => skipped.push('verdict'));
  await cap('verdict');
  await tryMascot('mascot-after-verdict');
  await tv.locator('#duel-verdict').click({ timeout: 1500 }).catch(() => {});
  const after = await until(async () => { const c = await dget(room, 'currentTurn'); return c == null ? { over: true } : c.phase === 'reprisal' ? c : null; }, 20000);
  if (after && !after.over) {
    await cap('reprisal');
    const rp = pages[byId[after.reprisalPlayerId]];
    await rp.getByRole('button', { name: /Skip Reprisal/i }).click().catch(() => {});
    await until(async () => (await dget(room, 'currentTurn')) == null, 10000);
  } else {
    // not offered: show the screen from a patched turn (the game's own fields)
    await dpatch(room, { currentTurn: { phase: 'reprisal', reprisalPlayerId: ids[bidders[0]], excludedGiftId: gift1, openerId: ids[opener1], giftId: gift1 } });
    await tv.waitForTimeout(300);
    await cap('reprisal', { note: 'patched in (not offered by play)' });
    await dpatch(room, { currentTurn: null });
  }
  await tv.waitForTimeout(800);
  const pc = await tv.locator('#card-party-score').count();
  await cap('between-later', { note: pc ? 'with the Party Score card' : 'no Party Score card on screen' });

  // ---- turn 2: a tie, then the patched phases that follow it
  const clearTurn = async (gid) => { await dpatch(room, { currentTurn: null, minigame: null, [`gifts/${gid}`]: null }); await tv.waitForTimeout(500); };
  t = await draw(host, room, 'Tie Gift');
  const gift2 = t.giftId, opener2 = byId[t.openerId], b2 = order(opener2);
  await bid(pages[b2[0]], 3); await bid(pages[b2[1]], 3);
  for (const n of b2.slice(2)) await bid(pages[n], 0);
  await revealNow(host);
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'reveal');
  await tv.waitForTimeout(3500);
  await cap('reveal-tie');
  const c1 = ids[b2[0]], c2 = ids[b2[1]];
  await dpatch(room, { 'currentTurn/phase': 'yield_choice', 'currentTurn/selectedC1': c1, 'currentTurn/selectedC2': c2 });
  await tv.waitForTimeout(300); await cap('yield-choice', { note: 'phase patched in' });
  await dpatch(room, { 'currentTurn/phase': 'yield_pending', 'currentTurn/yieldC1': c1, 'currentTurn/yieldC2': c2 });
  await tv.waitForTimeout(300); await cap('yield-pending', { note: 'phase patched in' });
  await dpatch(room, { 'currentTurn/phase': 'tiebreaker_pending' });
  await tv.waitForTimeout(300); await cap('tiebreaker-pending', { note: 'phase patched in' });
  await clearTurn(gift2);

  // ---- turn 3: nobody bids
  t = await draw(host, room, 'Nobody Wants This');
  const gift3 = t.giftId, opener3 = byId[t.openerId];
  for (const n of NAMES.filter((x) => x !== opener3)) await bid(pages[n], 0);
  await revealNow(host);
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'reveal');
  await tv.waitForTimeout(1500);
  await cap('reveal-nobids');
  await clearTurn(gift3);

  // ---- the endgame, patched in
  const A = ids[NAMES[1]], L = ids['Bartholomew-Alexander'];
  await dpatch(room, { phase: 'endgame', lastDuel: null, currentTurn: null, 'gifts/mf1': { name: 'A Suspiciously Heavy Fruitcake', ownerId: 'misfit', naughtyLevel: 1, misfitOrder: 1 } });
  await tv.waitForTimeout(500); await cap('endgame-idle', { note: 'phase patched in' });
  const E = { activePlayerId: L, misfitId: 'mf1', misfitName: 'A Suspiciously Heavy Fruitcake' };
  const bids = {}; NAMES.filter((n) => n !== 'Bartholomew-Alexander').forEach((n, i) => { if (i < 3) bids[ids[n]] = { amount: 3 - i, at: Date.now() }; });
  const step = async (name, turn, note) => { await dpatch(room, { currentTurn: turn }); await tv.waitForTimeout(400); await cap(name, { note: note || 'phase patched in' }); };
  await step('endgame-choice', { phase: 'endgame_choice', ...E });
  await step('endgame-steal', { phase: 'endgame_steal_select', ...E });
  await step('auction-bidding', { phase: 'endgame_bidding', ...E, bids: Object.fromEntries(Object.entries(bids).slice(0, 1)) });
  await step('auction-reveal', { phase: 'endgame_reveal', ...E, bids });
  await step('auction-nobids', { phase: 'endgame_nobids', ...E });
  await dpatch(room, { phase: 'ended', currentTurn: null });
  await tv.waitForTimeout(1500); await cap('ended', { note: 'phase patched in' });
}

try {
  if (LAB !== 'none') await runLab(LAB === 'full').catch((e) => { console.log('LAB FAILED', e.message); skipped.push('lab: ' + e.message.split('\n')[0]); });
  await runMain();
} catch (e) { console.log('MAIN FAILED', e.stack); skipped.push('main flow stopped: ' + e.message.split('\n')[0]); }
writeFileSync(join(out, 'skipped.json'), JSON.stringify({ skipped, tvErrors }, null, 1));
flush();
console.log('done:', records.length, 'records; skipped:', skipped);
await browser.close();
