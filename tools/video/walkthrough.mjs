// The walkthrough film for the site (web/public/site/walkthrough.mp4, shown on /watch.html), against `npm run dev`:
//   node tools/video/walkthrough.mjs <workDir> [--only record|cut] [--scenes main,north_pole_snowboard_cross,...]
// It plays a scripted game with real pages and records the shared screen and one phone (Holly's): a turn of the main
// game (the lobby, the bids, the reveal, the wheel, the winner, the ending), then four games from the Game Lab. Each
// scene is a stretch of those recordings, noted in <workDir>/marks.json. `cut` then lays every scene on a card with
// its caption (the cards are recorded from tools/video/card.html, in the site's own type, as their words are typed
// out) and joins them with ffmpeg. Silent, captions only. Run it again whenever a game's look changes.
import { chromium } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
const { fillSetup } = createRequire(import.meta.url)('../../e2e/setup-form.js');

const HERE = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : d);
const work = resolve(args.find((a, i) => !a.startsWith('--') && !args[i - 1]?.startsWith('--')) || 'walkthrough-work');
const only = opt('only', 'all');
const BASE = opt('base', 'http://localhost:5173'), DEBUG = opt('debug', 'http://127.0.0.1:8787');
const OUT = resolve(HERE, '..', '..', 'web', 'public', 'site');
const NAMES = ['Holly', 'Marisol', 'Nico', 'Priya', 'Sam', 'Uncle Ray'];
mkdirSync(work, { recursive: true });

/** The film, in order. `from` and `secs`: which stretch of a scene's recording (seconds after its mark). */
const FILM = [
  { card: 'title', secs: 5, big: 'How a YuleDuel plays', small: 'A gift exchange, but with consequences.' },
  { rec: 'main', mark: 'lobby', from: 0, secs: 5, say: 'Scan the code. Pick a face. No app, no excuses.' },
  { rec: 'main', mark: 'bidding', from: 0, secs: 8, say: 'Someone unwraps a gift. Everyone else quietly plots to take it.' },
  { rec: 'main', mark: 'reveal', from: 0, secs: 7, say: 'Bids out. The highest bidder gets to pick a fight.' },
  { rec: 'main', mark: 'wheel', from: 0.5, secs: 8, say: 'Settle it with a duel. Your own questionable games, or ten of ours.' },
  { card: 'games', secs: 7, big: 'Ten mini-games, played from your phones', small: "Now, let's see a few of them in action." },
  { rec: 'north_pole_snowboard_cross', mark: 'go', from: 9, secs: 8, say: 'North Pole Snowboard Cross. Steer with your thumb. Blame the phone.' },
  { rec: 'mecha_santa', mark: 'go', from: 3, secs: 8, say: 'Mecha Santa Mayhem. One robot Santa. Four drivers. Zero agreement.' },
  { rec: 'elf_tower_wars', mark: 'go', from: 34, secs: 8, say: 'Elf Snowball Chaos. Defend your tree. Rob theirs. It is the season.' },
  { rec: 'nutcracker_knockout', mark: 'go', from: 4, secs: 8, say: 'Nutcracker Knockout. Jab, block, dodge. Apologise later.' },
  { rec: 'main', mark: 'verdict', from: 0, secs: 5.6, say: 'Winner takes the gift. Loser takes it personally.' },
  { rec: 'main', mark: 'verdict', from: 7.2, secs: 7, say: 'Points for duels, for calling the winner, for the games. Yes, someone is keeping score.' },
  { rec: 'main', mark: 'ending', from: 0.6, secs: 8, say: 'Last gift opened, most Party points wins. Grudges expire at midnight.' },
  { card: 'end', secs: 4, big: 'Host a game at yuleduel.com', small: 'Nothing to install.' },
];
/** How long a card takes to type its words (tools/video/card.js types at this pace), and the least a scene then holds
 *  them still. A scene too short for its words is refused: nothing is cut off mid-sentence. */
const typed = (s) => { const w = s.say || s.small || ''; return ((s.rec ? 350 : s.card === 'games' ? 700 + 10 * 170 : 700) + [...w].reduce((n, c) => n + (/[.,:]/.test(c) ? 260 : 36), 0)) / 1000; };
const HOLD = 1.8;
for (const s of FILM) if (s.secs < typed(s) + HOLD) throw new Error(`"${s.say || s.small}" takes ${typed(s).toFixed(1)} s to type and its scene is ${s.secs} s: give it ${(typed(s) + HOLD).toFixed(1)} s or fewer words`);
const want = String(opt('scenes', [...new Set(FILM.filter((s) => s.rec).map((s) => s.rec))].join(','))).split(',');

const dget = async (room, p = '') => (await fetch(`${DEBUG}/debug/rooms/${room}${p ? '/' + p : ''}`)).json();
const until = async (fn, ms = 20000, step = 200) => { const t0 = Date.now(); for (;;) { const v = await fn(); if (v) return v; if (Date.now() - t0 > ms) return null; await new Promise((r) => setTimeout(r, step)); } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const marksFile = join(work, 'marks.json');
const marks = existsSync(marksFile) ? JSON.parse(readFileSync(marksFile, 'utf8')) : {};

let browser;
/** A page; `film`: record it (the video starts as the page opens, so `t0` is when its seconds are counted from). */
async function page(w, h, scale = 1, film = null) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: scale, ...(film ? { recordVideo: { dir: work, size: { width: film[0], height: film[1] } } } : {}) });
  const p = await ctx.newPage();
  p.t0 = Date.now();
  p.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
  return p;
}
async function createHost(settings = {}) {
  const host = await page(1440, 900);
  await host.goto(`${BASE}/host.html?mascots=0`);
  await fillSetup(host, settings);
  await host.getByRole('button', { name: /Create New Game/i }).click();
  await host.waitForSelector('#game-screen', { state: 'visible' });
  return { host, room: (await host.locator('#room-code-display').textContent()).trim() };
}
async function joinPhone(room, name, i, film = false) {
  // (the recording is of the page's own 390 x 844; a bigger frame only pads it, and `cut` crops to it)
  const p = await page(390, 844, film ? 2 : 1, film ? [780, 1688] : null);
  await p.goto(`${BASE}/player.html?room=${room}&testId=${i + 1}&name=${encodeURIComponent(name)}&mascots=0`);
  await p.getByRole('button', { name: /Join Game/i }).click();
  await p.waitForSelector('#game-screen', { state: 'visible' });
  return p;
}
/** The two recordings of a scene are kept under its name, with when each began and the scene's marks. */
async function keep(rec, tv, phone, at) {
  const tvPath = await tv.video().path(), phPath = await phone.video().path();
  await tv.context().close(); await phone.context().close();
  renameSync(tvPath, join(work, `${rec}-tv.webm`)); renameSync(phPath, join(work, `${rec}-phone.webm`));
  marks[rec] = { tv0: tv.t0, phone0: phone.t0, at };
  writeFileSync(marksFile, JSON.stringify(marks, null, 2));
  console.log('recorded', rec, Object.keys(at).join(' '));
}
async function bid(p, amount, seal = true) {
  const panel = p.locator('#bid-panel');
  await panel.waitFor({ state: 'visible', timeout: 10000 });
  if (amount === 0) await panel.getByRole('button', { name: 'Pass', exact: true }).click();
  else await panel.getByRole('button', { name: String(amount), exact: true }).click();
  if (seal) await panel.getByTestId('seal-bid').click();
}

/** One turn of the main game: the lobby, the bids, the reveal, the wheel, the host's verdict, and the ending. */
async function main() {
  const duelGames = ['Rock, Paper, Scissors', 'Thumb War', 'Staring Contest', 'Arm Wrestle', 'Rhyme Battle', 'Sprout Eating Contest'].join('\n');
  const { host, room } = await createHost({ 'vote-window': '0', 'duel-pick': 'wheel', 'phone-games': 'none', 'ready-check': 'off', 'practice-round': 'off', 'auto-draw': 'off', 'duel-games': duelGames });
  const tv = await page(1920, 1080, 1, [1920, 1080]);
  await tv.goto(`${BASE}/tv.html?room=${room}&mascots=0`);
  // (the film shows the site's address, not this computer's)
  await tv.evaluate(() => {
    const fix = () => { const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); for (let n = w.nextNode(); n; n = w.nextNode()) if (/\d+\.\d+\.\d+\.\d+(:\d+)?|localhost(:\d+)?/.test(n.nodeValue || '')) n.nodeValue = n.nodeValue.replace(/(\d+\.\d+\.\d+\.\d+|localhost)(:\d+)?(\/player\.html)?/, 'yuleduel.com'); };
    fix(); new MutationObserver(fix).observe(document.body, { childList: true, subtree: true, characterData: true });
  });
  const phones = {}, at = {};
  phones.Holly = await joinPhone(room, 'Holly', 0, true);
  for (let i = 1; i < NAMES.length; i++) { phones[NAMES[i]] = await joinPhone(room, NAMES[i], i); await sleep(500); }
  await tv.locator('#lobby-roster-list .roster-row').nth(NAMES.length - 1).waitFor({ timeout: 15000 });
  at.lobby = Date.now() - 4200;                                  // (the last guests arriving, then the full room)
  await sleep(1500);
  await host.getByRole('button', { name: /Start Game/i }).click();
  await until(async () => (await dget(room, 'phase')) === 'main');
  await host.getByTestId('draw').click();
  await host.getByTestId('gift-name').fill('Light-up llama slippers');
  await host.getByTestId('gift-submit').click();
  const turn = await until(async () => { const t = await dget(room, 'currentTurn'); return t?.phase === 'bidding' ? t : null; });
  const byId = Object.fromEntries(Object.entries((await dget(room, 'players')) || {}).map(([id, v]) => [id, v.name]));
  const opener = byId[turn.openerId];
  const bidders = NAMES.filter((n) => n !== opener), me = bidders.includes('Holly') ? 'Holly' : bidders[0], others = bidders.filter((n) => n !== me);
  if (me !== 'Holly') console.log('NOTE: Holly opened the gift, so the phone in the film is not a bidder: run it again');
  await sleep(1200);
  at.bidding = Date.now();
  await sleep(1200); await bid(phones[others[0]], 2);
  await sleep(900); await bid(phones[others[1]], 0);
  await sleep(700); await bid(phones[me], 3, false);
  await sleep(2200); await phones[me].locator('#bid-panel').getByTestId('seal-bid').click();
  await sleep(1500);
  for (const n of others.slice(2)) await bid(phones[n], n === others[2] ? 1 : 0);
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'reveal', 20000);
  at.reveal = Date.now();
  await sleep(7500);
  await phones[opener].getByRole('button', { name: /Fight/i }).first().click().catch(() => console.log('no Fight button'));
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'duel_pending');
  await sleep(600);
  await host.getByTestId('start-duel').click().catch(() => console.log('no Start now'));
  await until(async () => (await dget(room, 'currentTurn/phase')) === 'duel');
  at.wheel = Date.now();
  await sleep(11000);
  const t = await dget(room, 'currentTurn');
  const winner = Object.keys(byId).find((id) => byId[id] === me) || t.challengerId;
  const btn = host.getByTestId(`modal-winner-${winner}`);
  await btn.waitFor({ state: 'visible', timeout: 30000 }).catch(() => console.log('no winner button'));
  await host.getByTestId('close-voting').click({ timeout: 1500 }).catch(() => {});
  await btn.click().catch(() => console.log('winner click failed'));
  at.verdict = Date.now();
  // (the winner is on the shared screen for six seconds or so; then the scoreboard between turns, which the film holds on)
  await sleep(16000);
  await host.getByTestId('end-game').click().catch(() => console.log('no End game'));
  await host.getByTestId('dialog-confirm').click().catch(() => console.log('no confirm'));
  at.ending = Date.now();                                        // (the ending begins at once: the Party MVP, then the awards)
  await sleep(14000);
  await keep('main', tv, phones.Holly, at);
  for (const p of [host, ...Object.values(phones).slice(1)]) await p.context().close().catch(() => {});
}

/** A Game Lab game: Holly's phone and practice bots; the shared screen and her phone from the moment it starts. */
async function lab(gameId) {
  const { host, room } = await createHost({});
  const tv = await page(1920, 1080, 1, [1920, 1080]);
  await tv.goto(`${BASE}/tv.html?room=${room}&mascots=0`);
  await tv.addStyleTag({ content: '.arena-full-btn, .arena-full-title small { display: none !important; }' });   // (a game at a party, not a practice)
  const phone = await joinPhone(room, 'Holly', 0, true);
  await host.locator('#lobby-roster-list .roster-row').first().waitFor();
  await host.getByTestId('lab-open').click();
  const bots = gameId === 'nutcracker_knockout' ? 1 : 5;
  for (let i = 0; i < bots; i++) { await host.getByTestId('lab-add-bot').click(); await host.waitForTimeout(250); }
  await host.getByTestId('lab-game').selectOption(gameId);
  await host.waitForTimeout(300);
  if (await host.getByTestId('lab-duelist-0').count()) {
    const opts = await host.getByTestId('lab-duelist-0').locator('option').evaluateAll((os) => os.map((o) => [o.value, o.textContent]));
    const holly = opts.find(([, x]) => /Holly/.test(x || ''))?.[0], rest = opts.filter(([v, x]) => v && !/Holly/.test(x || ''));
    if (holly) await host.getByTestId('lab-duelist-0').selectOption(holly);
    if (rest[0]) await host.getByTestId('lab-duelist-1').selectOption(rest[0][0]);
  }
  await host.getByTestId('lab-start').click();
  const brief = tv.getByTestId('arena-briefing').or(tv.getByTestId('party-ready'));
  if (await brief.first().waitFor({ timeout: 5000 }).then(() => true, () => false)) {
    await phone.getByTestId('briefing-ready').or(phone.getByTestId('party-ready-btn')).first().click().catch(() => {});
    await brief.first().waitFor({ state: 'detached', timeout: 15000 }).catch(() => {});
  }
  const at = { go: Date.now() };
  // Holly plays: a thumb on whatever her phone offers (never a way out of the game)
  const last = Math.max(...FILM.filter((s) => s.rec === gameId).map((s) => s.from + s.secs)) + 1.5;
  while (Date.now() - at.go < last * 1000) {
    const pads = phone.locator('.ap button:enabled, [data-testid^="robot-"]:enabled, [data-testid="snowcross-jump"]:enabled');
    const n = await pads.count().catch(() => 0);
    if (n) await pads.nth(Math.floor(Math.random() * n)).dispatchEvent('pointerdown').catch(() => {});
    await phone.waitForTimeout(gameId === 'nutcracker_knockout' ? 380 : 700);
  }
  await keep(gameId, tv, phone, at);
  await host.context().close().catch(() => {});
}

/** The cards: a recording of each one as its words are typed out (a scene's caption under the two windows, the title
 *  cards, the list of the games). `cards.json` says how far into each recording the typing starts. */
async function cards() {
  const url = 'file:///' + join(HERE, 'card.html').replace(/\\/g, '/'), starts = [];
  for (let i = 0; i < FILM.length; i++) {
    const s = FILM[i];
    const p = await page(1920, 1080, 1, [1920, 1080]);
    await p.goto(`${url}?kind=${s.card || 'scene'}&big=${encodeURIComponent(s.big || '')}&small=${encodeURIComponent(s.small || s.say || '')}&base=${encodeURIComponent(BASE)}`);
    await p.evaluate(() => document.fonts.ready);
    await p.waitForLoadState('networkidle');
    await p.waitForTimeout(700);
    starts.push((Date.now() - p.t0) / 1000);
    await p.evaluate(() => window.play());
    await p.waitForTimeout(s.secs * 1000 + 600);
    const path = await p.video().path();
    await p.context().close();
    renameSync(path, join(work, `card-${i}.webm`));
    console.log('card', i);
  }
  writeFileSync(join(work, 'cards.json'), JSON.stringify(starts));
  // the mask: the rounded corners of the two windows, on nothing, to lay over them
  const m = await page(1920, 1080);
  await m.goto(`${url}?kind=mask&base=${encodeURIComponent(BASE)}`);
  await m.screenshot({ path: join(work, 'mask.png'), omitBackground: true });
  await m.context().close();
}

/** Where the two windows sit on a scene's card (tools/video/card.html draws their frames at the same places). */
const TV = { x: 70, y: 60, w: 1408, h: 792 }, PHONE = { x: 1552, y: 150, w: 300, h: 649 };
function cut() {
  const ff = (a) => execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...a], { stdio: 'inherit' });
  const parts = [], starts = JSON.parse(readFileSync(join(work, 'cards.json'), 'utf8'));
  FILM.forEach((s, i) => {
    const out = join(work, `part-${i}.mp4`), card = ['-ss', starts[i].toFixed(2), '-t', String(s.secs), '-i', join(work, `card-${i}.webm`)], fade = `fade=t=in:st=0:d=0.3:color=0xeceef2,fade=t=out:st=${(s.secs - 0.3).toFixed(2)}:d=0.3:color=0xeceef2`;   // (scenes fade through the card's own pale grey, not black)
    const enc = ['-r', '30', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-an', out];
    if (s.card) ff([...card, '-vf', `setpts=PTS-STARTPTS,${fade},fps=30`, '-t', String(s.secs), ...enc]);
    else {
      const m = marks[s.rec];
      if (!m) throw new Error(`no recording of ${s.rec}: run --only record first`);
      const tvAt = ((m.at[s.mark] - m.tv0) / 1000 + s.from).toFixed(2), phAt = ((m.at[s.mark] - m.phone0) / 1000 + s.from).toFixed(2);
      ff([...card, '-ss', tvAt, '-t', String(s.secs), '-i', join(work, `${s.rec}-tv.webm`), '-ss', phAt, '-t', String(s.secs), '-i', join(work, `${s.rec}-phone.webm`), '-i', join(work, 'mask.png'),
        '-filter_complex', `[1:v]scale=${TV.w}:${TV.h},setpts=PTS-STARTPTS[tv];[2:v]crop=390:844:0:0,scale=${PHONE.w}:${PHONE.h}:flags=lanczos,setpts=PTS-STARTPTS[ph];[0:v]setpts=PTS-STARTPTS[card];[card][tv]overlay=${TV.x}:${TV.y}[a];[a][ph]overlay=${PHONE.x}:${PHONE.y}[b];[b][3:v]overlay=0:0,${fade},fps=30`, '-t', String(s.secs), ...enc]);
    }
    parts.push(out);
    console.log('cut', i, s.card || `${s.rec}/${s.mark}`);
  });
  const list = join(work, 'parts.txt');
  writeFileSync(list, parts.map((p) => `file '${p.replace(/\\/g, '/')}'`).join('\n'));
  const film = join(OUT, 'walkthrough.mp4');
  ff(['-f', 'concat', '-safe', '0', '-i', list, '-vf', 'scale=1280:720:flags=lanczos', '-r', '30', '-c:v', 'libx264', '-preset', 'slow', '-crf', '24', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', film]);
  // the picture a visitor sees before pressing play: the reveal, a second in
  const poster = FILM.findIndex((s) => s.mark === 'reveal'), before = FILM.slice(0, poster).reduce((n, s) => n + s.secs, 0);
  ff(['-ss', String(before + 4), '-i', film, '-frames:v', '1', '-c:v', 'libwebp', '-quality', '82', join(OUT, 'walkthrough-poster.webp')]);
  console.log('film:', film, `${FILM.reduce((n, s) => n + s.secs, 0)} s`);
}

if (!['all', 'record', 'cut'].includes(only)) throw new Error('--only record | cut');
if (only !== 'cut') {
  browser = await chromium.launch();
  for (const rec of want) { if (rec === 'main') await main(); else await lab(rec); }
  await browser.close();
}
if (only !== 'record') {
  browser = await chromium.launch();
  await cards();
  await browser.close();
  cut();
}
