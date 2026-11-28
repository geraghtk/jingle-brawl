// Pictures of the real game for the public landing page (web/index.html), against `npm run dev`:
//   node tools/shots/site-shots.mjs <outDir> [--only main|lab|page] [--games reindeer_ring_toss,nutcracker_knockout]
// Main game: a host, six phones with ordinary names, one turn played by hand (bidding, the reveal, the duel),
// the TV at 1920 x 1080 and one phone (390 x 844 at 2x) at its bid panel. Then each Game Lab game, one phone
// and practice bots: the TV a few seconds in and the phone at the same moment. PNGs; tools/shots/site-webp.py
// turns the chosen ones into web/public/site/*.webp.
import { chromium } from '@playwright/test';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : d);
const out = args.find((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--')) || 'site-shots';
const only = opt('only', 'all');
const BASE = opt('base', 'http://localhost:5173'), DEBUG = opt('debug', 'http://127.0.0.1:8787');
const GAMES = String(opt('games', 'reindeer_ring_toss,nutcracker_knockout,mecha_santa,pass_the_gremlin,elf_tower_wars,gift_conveyor')).split(',');
const NAMES = ['Holly', 'Marisol', 'Nico', 'Priya', 'Sam', 'Uncle Ray'];
mkdirSync(out, { recursive: true });

const dget = async (room, p = '') => (await fetch(`${DEBUG}/debug/rooms/${room}${p ? '/' + p : ''}`)).json();
const until = async (fn, ms = 15000, step = 200) => { const t0 = Date.now(); for (;;) { const v = await fn(); if (v) return v; if (Date.now() - t0 > ms) return null; await new Promise((r) => setTimeout(r, step)); } };

const browser = await chromium.launch();
const page = async (w, h, scale = 1) => {
  const p = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: scale })).newPage();
  p.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
  return p;
};

async function createHost(settings = {}) {
  const host = await page(1440, 900);
  await host.goto(`${BASE}/host.html?mascots=0`);
  await host.getByTestId('setup-open-all').click();
  for (const [id, value] of Object.entries(settings)) {
    const el = host.locator(`#setting-${id}`);
    if (!(await el.count())) { console.log('no setting', id); continue; }
    const kind = await el.evaluate((e) => (e.tagName === 'INPUT' ? e.type : e.tagName.toLowerCase()));
    if (kind === 'select') await el.selectOption(value); else if (kind === 'checkbox') await el.setChecked(!!value); else await el.fill(String(value));
  }
  await host.getByRole('button', { name: /Create New Game/i }).click();
  await host.waitForSelector('#game-screen', { state: 'visible' });
  return { host, room: (await host.locator('#room-code-display').textContent()).trim() };
}
async function joinPhone(room, name, i, scale = 1) {
  const p = await page(390, 844, scale);
  await p.goto(`${BASE}/player.html?room=${room}&testId=${i + 1}&name=${encodeURIComponent(name)}&mascots=0`);
  await p.getByRole('button', { name: /Join Game/i }).click();
  await p.waitForSelector('#game-screen', { state: 'visible' });
  return p;
}
async function bid(p, amount, seal = true) {
  const panel = p.locator('#bid-panel');
  await panel.waitFor({ state: 'visible', timeout: 10000 });
  if (amount === 0) await panel.getByRole('button', { name: 'Pass', exact: true }).click();
  else await panel.getByRole('button', { name: String(amount), exact: true }).click();
  if (seal) await panel.getByTestId('seal-bid').click();
}

async function main() {
  // the host's own list of room duels, with one family tradition on it (the landing page's "bring your own")
  const duelGames = ['Rock, Paper, Scissors', 'Thumb War', 'Staring Contest', 'Arm Wrestle', 'Rhyme Battle', 'Sprout Eating Contest'].join('\n');
  const settings = { 'vote-window': '30', 'duel-pick': 'wheel', 'duel-table-games': 'off', 'ready-check': 'off', 'practice-round': 'off', 'auto-draw': 'off', 'duel-games': duelGames };
  const { host, room } = await createHost(settings);
  console.log('room', room);
  const tv = await page(1920, 1080);
  await tv.goto(`${BASE}/tv.html?room=${room}&mascots=0`);
  const phones = {};
  for (let i = 0; i < NAMES.length; i++) phones[NAMES[i]] = await joinPhone(room, NAMES[i], i, i === 0 ? 2 : 1);
  await tv.locator('#lobby-roster-list .roster-row').nth(NAMES.length - 1).waitFor({ timeout: 15000 });
  await tv.waitForTimeout(800);
  await tv.screenshot({ path: join(out, 'tv-lobby.png') });
  await host.getByRole('button', { name: /Start Game/i }).click();
  await until(async () => (await dget(room, 'phase')) === 'main');
  await host.getByTestId('draw').click();
  await host.getByTestId('gift-name').fill('Light-up llama slippers');
  await host.getByTestId('gift-submit').click();
  const turn = await until(async () => { const t = await dget(room, 'currentTurn'); return t?.phase === 'bidding' ? t : null; });
  const players = (await dget(room, 'players')) || {};
  const byId = Object.fromEntries(Object.entries(players).map(([id, v]) => [id, v.name]));
  const opener = byId[turn.openerId];
  const bidders = NAMES.filter((n) => n !== opener);
  const me = bidders.includes('Holly') ? 'Holly' : bidders[0];
  const others = bidders.filter((n) => n !== me);
  await bid(phones[others[0]], 2);
  await bid(phones[others[1]], 0);
  await bid(phones[me], 3, false);                    // chosen, not sealed yet: the panel as a guest sees it
  await phones[me].waitForTimeout(500);
  await phones[me].screenshot({ path: join(out, 'phone-bid.png') });
  await tv.waitForTimeout(500);
  await tv.screenshot({ path: join(out, 'tv-bidding.png') });
  await phones[me].locator('#bid-panel').getByTestId('seal-bid').click();
  for (const n of others.slice(2)) await bid(phones[n], n === others[2] ? 1 : 0);
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'reveal', 20000);
  await tv.waitForTimeout(3500);
  await tv.screenshot({ path: join(out, 'tv-reveal.png') });
  await phones[me].screenshot({ path: join(out, 'phone-reveal.png') });
  await phones[opener].getByRole('button', { name: /Fight/i }).first().click().catch(() => {});
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'duel_pending');
  await host.waitForTimeout(800);
  await host.getByTestId('start-duel').click().catch(() => console.log('no Start now'));   // the host's Start now (else both duellists' Ready)
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'duel');
  // the wheel on the shared screen: a frame every 600 ms through the spin, the landing and the hold (wheel-*.png)
  for (let i = 0; i < 16; i++) { await tv.screenshot({ path: join(out, `wheel-${i}.png`) }); await tv.waitForTimeout(600); }
  await tv.locator('#duel-modal-overlay .vote-gate').first().waitFor({ state: 'visible', timeout: 40000 }).catch(() => {});
  await tv.waitForTimeout(1500);
  await tv.screenshot({ path: join(out, 'tv-duel.png') });
  const caller = Object.entries(phones).find(([n]) => n !== opener && n !== me)?.[1];
  if (caller) await caller.screenshot({ path: join(out, 'phone-call.png') });
}

async function lab(gameId) {
  const { host, room } = await createHost({});
  const tv = await page(1920, 1080);
  await tv.goto(`${BASE}/tv.html?room=${room}&mascots=0`);
  const phone = await joinPhone(room, 'Holly', 0, 2);
  await host.locator('#lobby-roster-list .roster-row').first().waitFor();
  await host.getByTestId('lab-open').click();
  const bots = gameId === 'nutcracker_knockout' ? 1 : 5;   // (a game for two: the Lab wants exactly two players)
  for (let i = 0; i < bots; i++) { await host.getByTestId('lab-add-bot').click(); await host.waitForTimeout(250); }
  await host.getByTestId('lab-game').selectOption(gameId);
  await host.waitForTimeout(300);
  if (await host.getByTestId('lab-duelist-0').count()) {
    const opts = await host.getByTestId('lab-duelist-0').locator('option').evaluateAll((os) => os.map((o) => [o.value, o.textContent]));
    const holly = opts.find(([, t]) => /Holly/.test(t || ''))?.[0];
    const rest = opts.filter(([v, t]) => v && !/Holly/.test(t || ''));
    if (holly) await host.getByTestId('lab-duelist-0').selectOption(holly);
    if (rest[0]) await host.getByTestId('lab-duelist-1').selectOption(rest[0][0]);
  }
  await host.getByTestId('lab-start').click();
  const brief = tv.getByTestId('arena-briefing').or(tv.getByTestId('party-ready'));
  if (await brief.first().waitFor({ timeout: 5000 }).then(() => true, () => false)) {
    await phone.getByTestId('briefing-ready').or(phone.getByTestId('party-ready-btn')).first().click().catch(() => {});
    await brief.first().waitFor({ state: 'detached', timeout: 15000 }).catch(() => {});
  }
  const at = { reindeer_ring_toss: [8, 16], nutcracker_knockout: [5, 12], mecha_santa: [6, 14], pass_the_gremlin: [5, 12], elf_tower_wars: [6, 30], gift_conveyor: [10, 20] }[gameId] || [6, 14];
  const t0 = Date.now();
  // Knockout and Ring Toss: the phone does something, so the TV is not two robots standing still
  let busy = true;
  const tapper = (async () => {
    while (busy) {
      const pads = phone.locator('[data-testid^="robot-"], [data-testid^="rt-"], button');
      const n = await pads.count().catch(() => 0);
      if (gameId === 'nutcracker_knockout' && n) await pads.nth(Math.floor(Math.random() * n)).click({ timeout: 300 }).catch(() => {});
      if (gameId === 'reindeer_ring_toss') {
        const b = await phone.viewportSize();
        await phone.mouse.move(b.width / 2, b.height * 0.8); await phone.mouse.down();
        await phone.mouse.move(b.width / 2 + (Math.random() - 0.5) * 30, b.height * 0.35, { steps: 4 }); await phone.mouse.up();
      }
      await phone.waitForTimeout(450);
    }
  })();
  for (const s of at) {
    await tv.waitForTimeout(Math.max(0, t0 + s * 1000 - Date.now()));
    await tv.screenshot({ path: join(out, `${gameId}-tv-${s}.png`) });
    await phone.screenshot({ path: join(out, `${gameId}-phone-${s}.png`) });
    console.log('shot', gameId, s);
  }
  busy = false;
  await tapper;
  await tv.context().close(); await phone.context().close(); await host.context().close();
}

// --only page: the landing page itself at four sizes (the first screen with the one-time notice up, as a newcomer
// sees it; the whole page without it), plus the rule pages that share pages.css. Prints the page's weight.
async function pages() {
  for (const [w, h] of [[390, 844], [768, 1024], [1366, 768], [1920, 1080]]) {
    const first = await page(w, h);
    await first.goto(`${BASE}/`);
    await first.evaluate(() => document.fonts.ready);
    await first.waitForTimeout(1200);
    await first.screenshot({ path: join(out, `home-${w}-first.png`) });
    const wide = await first.evaluate(() => document.documentElement.scrollWidth);
    console.log(`home ${w}x${h}: scrollWidth ${wide}${wide > w ? '  << SCROLLS SIDEWAYS' : ''}`);
    await first.context().close();
    const full = await page(w, h);
    await full.addInitScript(() => { try { localStorage.setItem('jb_notice', '9'); } catch { /* */ } });
    let bytes = 0;
    full.on('response', async (r) => { try { bytes += (await r.body()).length; } catch { /* */ } });
    await full.goto(`${BASE}/`);
    await full.evaluate(async () => {   // through the page, so every lazy picture and every reveal has happened
      for (let y = 0; y < document.body.scrollHeight; y += 400) { window.scrollTo(0, y); await new Promise((r) => setTimeout(r, 60)); }
      window.scrollTo(0, 0);
    });
    await full.waitForTimeout(1200);
    await full.screenshot({ path: join(out, `home-${w}-full.png`), fullPage: true });
    if (w === 1366) console.log(`page weight (dev server, unminified): ${Math.round(bytes / 1024)} KB`);
    await full.context().close();
  }
  for (const p of ['rules.html', 'play-anywhere.html']) {
    const r = await page(1366, 768);
    await r.addInitScript(() => { try { localStorage.setItem('jb_notice', '9'); } catch { /* */ } });
    await r.goto(`${BASE}/${p}`);
    await r.waitForTimeout(800);
    await r.screenshot({ path: join(out, `${p.replace('.html', '')}-1366-first.png`) });
    await r.context().close();
  }
}

try {
  if (only === 'page') await pages();
  else {
    if (only !== 'lab') await main().catch((e) => console.log('MAIN FAILED', e.message));
    if (only !== 'main') for (const g of GAMES) await lab(g).catch((e) => console.log('LAB FAILED', g, e.message));
  }
} finally {
  await browser.close();
}
