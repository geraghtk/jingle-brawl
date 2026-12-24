// @ts-check
const { expect } = require('@playwright/test');
const { fillSetup } = require('./setup-form');
// Shared helpers for game-flow tests.
//
// Philosophy: drive the game the way a real host + players would (clicking every
// button the game legitimately requires), then assert INVARIANTS that must hold
// no matter the rules — chips never negative, gifts never orphaned or duplicated,
// player.giftId <-> gift.ownerId always consistent, the turn always resolves, and
// zero page errors. We do NOT bake in expected chip totals for ambiguous rules
// (e.g. Santa Tax split); those are reported for review instead of asserted.
//
// State is read straight from the room server's debug API (--debug-api, this machine only): a
// missing path reads as null.

const BASE = process.env.BASE_URL || 'http://localhost:4173'; // see playwright.config.js
// Phones can be served separately (PLAYER_BASE=…, e.g. React phones against the original host)
const PLAYER_BASE = process.env.PLAYER_BASE || BASE;
const JSON_BODY = { 'Content-Type': 'application/json' };
// The debug API answers only on the server's own address (in dev: npm run dev's :8787, not the proxied :5173)
const DEBUG_BASE = process.env.DEBUG_BASE || (/:5173$/.test(BASE) ? 'http://127.0.0.1:8787' : BASE);
const debugUrl = (roomCode, path = '') => `${DEBUG_BASE}/debug/rooms/${roomCode}${path ? '/' + path : ''}`;

async function dbGet(roomCode, path = '') {
  return (await fetch(debugUrl(roomCode, path))).json();
}

/** A direct write (the debug API) — for injecting state a test can't reach by clicking. */
async function dbPut(roomCode, path, value) {
  const res = await fetch(debugUrl(roomCode, path), { method: 'PUT', headers: JSON_BODY, body: JSON.stringify(value) });
  if (!res.ok) throw new Error(`dbPut ${path} failed: ${res.status}`);
  return value;
}

/** Poll until fn(game) returns truthy; returns that value. */
async function waitForGame(roomCode, fn, { timeout = 15000, label = 'condition' } = {}) {
  const t0 = Date.now();
  let last;
  while (Date.now() - t0 < timeout) {
    last = await dbGet(roomCode);
    const result = fn(last);
    if (result) return result;
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(
    `Timed out waiting for ${label}.\n  phase: ${last?.phase}\n  currentTurn: ${JSON.stringify(last?.currentTurn)}`
  );
}

/** phase === null waits for the turn to be over (currentTurn cleared). */
async function waitForTurnPhase(roomCode, phase, timeout = 15000) {
  return waitForGame(
    roomCode,
    (g) =>
      phase === null
        ? g.currentTurn == null ? { over: true } : false
        : g.currentTurn?.phase === phase ? g.currentTurn : false,
    { timeout, label: `turn phase ${phase === null ? 'null (turn resolved)' : phase}` }
  );
}

// --- Invariants -----------------------------------------------------------

/**
 * Returns a list of invariant-violation strings (empty = healthy).
 * These are properties that must hold in every stable game state.
 */
function invariantErrors(game) {
  const errors = [];
  const players = game.players || {};
  const gifts = game.gifts || {};
  const ids = new Set(Object.keys(players));

  for (const [id, p] of Object.entries(players)) {
    if (typeof p.chips !== 'number' || Number.isNaN(p.chips)) errors.push(`${p.name}: chips not a number (${p.chips})`);
    else if (p.chips < 0) errors.push(`${p.name}: negative chips (${p.chips})`);
  }

  // Gift owner must be a real player or the misfit pile
  for (const g of Object.values(gifts)) {
    if (g.ownerId != null && g.ownerId !== 'misfit' && !ids.has(g.ownerId)) {
      errors.push(`gift "${g.name}": dangling ownerId ${g.ownerId}`);
    }
  }

  // No player holds more than one gift
  const held = {};
  for (const [gid, g] of Object.entries(gifts)) {
    if (g.ownerId && g.ownerId !== 'misfit') (held[g.ownerId] ||= []).push(g.name);
  }
  for (const [id, names] of Object.entries(held)) {
    if (names.length > 1) errors.push(`${players[id]?.name || id}: holds ${names.length} gifts (${names.join(', ')})`);
  }

  // player.giftId and gift.ownerId must agree both ways
  for (const [id, p] of Object.entries(players)) {
    if (p.giftId) {
      const g = gifts[p.giftId];
      if (!g) errors.push(`${p.name}: giftId ${p.giftId} points to no gift`);
      else if (g.ownerId !== id) errors.push(`${p.name}: giftId ${p.giftId} but that gift.ownerId is ${g.ownerId}`);
    }
  }
  for (const [gid, g] of Object.entries(gifts)) {
    if (g.ownerId && g.ownerId !== 'misfit') {
      const p = players[g.ownerId];
      if (p && p.giftId !== gid) errors.push(`gift "${g.name}": owned by ${p.name} but their giftId is ${p.giftId}`);
    }
  }

  return errors;
}

async function assertInvariants(roomCode, label = '') {
  const game = await dbGet(roomCode);
  const errors = invariantErrors(game);
  if (errors.length) {
    throw new Error(`Invariant violation${label ? ` [${label}]` : ''}:\n  - ${errors.join('\n  - ')}`);
  }
  return game;
}

// --- Page-error capture ---------------------------------------------------

/** Attach a pageerror listener; pushes into and returns a live array. */
function trackErrors(page, who) {
  const errors = [];
  page.on('pageerror', (e) => errors.push(`${who}: ${e.message}`));
  return errors;
}

// --- Setup ----------------------------------------------------------------

/**
 * Create a game from the host setup screen. `settings` maps setup-screen <select>
 * ids (without the "setting-" prefix) to option values, e.g.
 * { 'starting-chips': '15', 'tiebreaker-method': 'whack_elf' }.
 */
/** The one-time notice about what the device keeps, already dismissed: it is a card over the foot of the setup and
 *  join screens, and the suite is about the game (e2e/consent.spec.js tests the notice itself). */
async function quietNotice(ctx) {
  await ctx.addInitScript(() => { try { localStorage.setItem('jb_notice', '999'); } catch { /* no storage: it shows */ } });
  return ctx;
}

async function createGame(browser, settings = {}) {
  const ctx = await quietNotice(await browser.newContext({ viewport: { width: 1440, height: 900 } }));
  const host = await ctx.newPage();
  const errors = trackErrors(host, 'HOST');
  await host.goto(`${BASE}/host.html`);
  // Most tests call duels straight away: no duel-vote wait unless a test asks for one
  // (the setting only exists in the React host)
  // …and no duel-game pick/wheel (duelPick off) unless a test asks for one
  // …and only the in-app duel games a test ticks itself ('duel-table-games' off: the screen's default ticks the team games)
  // …and no instructions-and-ready stage before a mini-game ('ready-check' off) unless a test asks for it
  // …and only the games on phones a test ticks itself ('phone-games' none: the screen's default ticks nearly all of them)
  // …and the six room duels Setup starts with, fights being any ticked game (setup-form.js) unless a test says 'room'
  const ROOM_SIX = ['Rock, Paper, Scissors', 'Thumb War', 'Staring Contest', 'Odds & Evens', 'Arm Wrestle', 'Rhyme Battle'].join('\n');
  const all = { 'vote-window': '0', 'duel-pick': 'off', 'phone-games': 'none', 'ready-check': 'off', 'practice-round': 'off', 'auto-draw': 'off', 'game-length': 'off', 'duel-games': ROOM_SIX, ...settings };
  if ('duel-table-games' in settings) delete all['phone-games'];
  // …and no how-to-play film after Start (setup-form.js) unless a test is about it (e2e/film.spec.js)
  // …and no bonus rounds ('game-length' off) unless a test asks for them (e2e/bonus.spec.js)
  await fillSetup(host, all, ['vote-window', 'duel-pick', 'ready-check', 'practice-round', 'auto-draw', 'game-length']);
  await host.getByRole('button', { name: /Create New Game/i }).click();
  await host.waitForSelector('#game-screen', { state: 'visible' });
  const roomCode = (await host.locator('#room-code-display').textContent()).trim();
  return { host, hostCtx: ctx, roomCode, errors };
}

/** A direct multi-path update of a room (keys are paths in the game). */
async function dbPatch(roomCode, updates) {
  const res = await fetch(debugUrl(roomCode), { method: 'PATCH', headers: JSON_BODY, body: JSON.stringify(updates) });
  if (!res.ok) throw new Error(`dbPatch failed: ${res.status}`);
  return updates;
}

async function joinPlayers(browser, roomCode, names) {
  const pages = {};
  const contexts = [];
  const errors = []; // shared live array of all player page errors
  for (let i = 0; i < names.length; i++) {
    const ctx = await quietNotice(await browser.newContext({ viewport: { width: 390, height: 844 } }));
    contexts.push(ctx);
    const page = await ctx.newPage();
    page.on('pageerror', (e) => errors.push(`PLAYER ${names[i]}: ${e.message}`));
    await page.goto(`${PLAYER_BASE}/player.html?room=${roomCode}&testId=${i}&name=${names[i]}`);
    await page.getByRole('button', { name: /Join Game/i }).click();
    await page.waitForSelector('#game-screen', { state: 'visible' });
    pages[names[i]] = page;
  }
  return { pages, contexts, errors };
}

async function playersByName(roomCode) {
  const players = (await dbGet(roomCode, 'players')) || {};
  const map = {};
  for (const [id, p] of Object.entries(players)) map[p.name] = { id, ...p };
  return map;
}

async function startGame(host, roomCode) {
  await host.getByRole('button', { name: /Start Game/i }).click();
  let g = await waitForGame(roomCode, (x) => (x.phase === 'main' ? x : false), { label: 'main phase' });
  if (g.film) {   // (a game made with Setup as it stands: the how-to-play film comes first; e2e/film.spec.js is the test of it)
    await host.getByTestId('film-skip').click();
    g = await waitForGame(roomCode, (x) => (x.film == null ? x : false), { label: 'the film is skipped' });
  }
  // the opening word on the Party Score is on the shared screen until the host moves on: the suite moves on at once
  // (e2e/standings.spec.js is the test of it, and presses Start itself)
  if (typeof g.intro === 'number') {
    await host.getByTestId('intro-continue').click();
    await waitForGame(roomCode, (x) => x.intro == null, { label: 'the opening word is over' });
  }
}

async function drawGift(host, roomCode, giftName) {
  await host.getByTestId('draw').click();
  await host.getByTestId('gift-name').fill(giftName); // the console's own dialog (host/Dialogs.tsx), never a native prompt
  await host.getByTestId('gift-submit').click();
  return waitForTurnPhase(roomCode, 'bidding');
}

function openerNameOf(turn, playersMap) {
  return Object.values(playersMap).find((p) => p.id === turn.openerId).name;
}

async function submitBid(page, amount) {
  const panel = page.locator('#bid-panel');
  await panel.waitFor({ state: 'visible', timeout: 10000 });
  if (amount === 0) await panel.getByRole('button', { name: 'Pass', exact: true }).click();
  else await panel.getByRole('button', { name: String(amount), exact: true }).click();
  await panel.getByTestId('seal-bid').click();
}

/** Everyone except opener bids; bids = { Bob: 2, Charlie: 0 }. Missing => 0 (pass). */
async function allBid(pages, openerName, bids) {
  for (const [name, page] of Object.entries(pages)) {
    if (name === openerName || name.startsWith('_')) continue;
    await submitBid(page, bids[name] ?? 0);
  }
}

/** The bids are revealed: by the host's button, or by the room itself a moment after the last bid (core/hostauto.ts:
 *  the button is the host's way to reveal early). Either way, wait until they are. */
async function revealBids(host) {
  const button = host.getByRole('button', { name: /Reveal All Bids/i });
  await button.click({ timeout: 1500 }).catch(() => {});
  await expect(host.getByRole('button', { name: /Reveal All Bids/i })).toHaveCount(0, { timeout: 8000 });
}

// --- Host / player choice actions ----------------------------------------

/** An in-app duel game starts: the host's button, or the room by itself a moment after the duel is known (core/hostauto.ts). */
async function startDuelApp(host) {
  await host.getByTestId('start-duel-app').click({ timeout: 4000 }).catch(() => {});
}
const clickStartDuel = (host) => host.getByTestId('start-duel').click();   // (the host's Start now: a duel otherwise waits for both duelists' Ready)
const clickStartYieldDuel = (host) => host.getByTestId('start-yield-duel').click();
const clickStartTiebreakerDuel = (host) => host.getByRole('button', { name: /Start Tiebreaker Duel/i }).click();

/** Normal duel winner — button lives in the duel modal footer. */
/**
 * Play a tie's party game to the end from the host, with a chosen finishing order. Use it with
 * Sketch-Off for a guaranteed order: Whack-an-Elf phones keep reporting their own live scores.
 *
 * (`ranking` = player ids, best first; the rest of the table scores nothing). Works for
 * Whack-an-Elf (scores) and Sketch-Off (votes). Returns the duel turn that follows.
 */
async function settlePartyTie(host, roomCode, ranking) {
  const phase = (ph) => waitForGame(roomCode, (g) => (g.minigame?.phase === ph ? g.minigame : false), { label: `party ${ph}`, timeout: 20000 });
  // The host moves on by itself once everyone is done — so "Skip ahead" only if it hasn't
  // (a skip that lands on the NEXT phase would jump right past it).
  const moveOn = async (from, to) => {
    await host.waitForTimeout(1200);
    if ((await dbGet(roomCode, 'minigame/phase')) === from) await host.getByTestId('skip-party-phase').click();
    return phase(to);
  };
  const mg = await phase('intro');
  await moveOn('intro', 'playing');
  if (mg.type === 'whack_elf') {
    await dbPatch(roomCode, Object.fromEntries(ranking.map((id, i) => [`minigame/scores/${id}`, { score: 10 * (ranking.length - i), final: true }])));
    await moveOn('playing', 'results');
  } else {
    // Sketch-Off: everyone hands in, then the votes follow the ranking
    await dbPatch(roomCode, Object.fromEntries(mg.participants.map((id) => [`minigame/submissions/${id}`, 'data:,'])));
    await moveOn('playing', 'voting');
    // everyone backs ranking[0]; ranking[0] backs ranking[1] → that order on top
    await dbPatch(roomCode, Object.fromEntries(mg.participants.map((voter) =>
      [`minigame/votes/${voter}`, voter === ranking[0] ? ranking[1] : ranking[0]])));
    await moveOn('voting', 'results');
  }
  await host.waitForTimeout(1200);
  if ((await dbGet(roomCode, 'minigame/phase')) === 'results') await host.getByTestId('skip-party-phase').click();
  return waitForTurnPhase(roomCode, 'duel');
}

/** Click "X wins" on the console (the turn panel's buttons: the duel itself is on the shared screen). */
async function declareWinner(host, name, { keepVerdict = false } = {}) {
  const btn = host.locator('#action-buttons').getByRole('button', { name: new RegExp(`${name} wins`, 'i') });
  await btn.waitFor({ state: 'visible', timeout: 10000 });
  await btn.click();
  if (!keepVerdict) await dismissVerdict(host);
}

/** A shared screen's verdict show, tapped away (the console has none: pass a shared screen's page to use this). */
async function dismissVerdict(page) {
  if (await page.locator('#duel-verdict').count()) await page.locator('#duel-verdict').click({ timeout: 2500 }).catch(() => {});
}

/** Tiebreak winner — buttons live in the turn panel (no modal for tiebreaks). */
async function declareTiebreakWinner(host, name) {
  const btn = host.locator('#action-buttons').getByRole('button', { name: new RegExp(`${name} Wins`, 'i') });
  await btn.waitFor({ state: 'visible', timeout: 10000 });
  await btn.click();
}

const openerKeeps = (page) => page.getByRole('button', { name: /Keep My Gift/i }).click();
const openerFights = (page) => page.getByRole('button', { name: /Fight/i }).first().click();
const openerYields = (page) => page.getByRole('button', { name: /Yield!/i }).first().click();
const skipReprisal = (page) => page.getByRole('button', { name: /Skip Reprisal/i }).click();

/**
 * After a winner is declared, the turn resolves to either null or 'reprisal'.
 * If reprisal, the loser skips it (pass `pagesById` to click their phone).
 */
async function resolveDuel(host, roomCode, pagesById) {
  const state = await waitForGame(
    roomCode,
    (g) => (g.currentTurn == null ? { over: true } : g.currentTurn.phase === 'reprisal' ? g.currentTurn : false),
    { label: 'duel resolution (turn null or reprisal)', timeout: 20000 }
  );
  if (state.over) return;
  // Reprisal offered — skip it to end the turn cleanly
  const page = pagesById?.[state.reprisalPlayerId];
  if (page) {
    await skipReprisal(page);
    await waitForTurnPhase(roomCode, null);
  }
}

// --- Shared journeys and small pieces -------------------------------------

/** The TV page in its own context, its page errors collected (as strings) into a live array.
 *  `ctxOptions` go to newContext (e.g. `{ reducedMotion: 'reduce' }`); the viewport defaults to 1600x900. */
async function openTv(browser, roomCode, ctxOptions = {}) {
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 900 }, ...ctxOptions });
  const tv = await ctx.newPage();
  const errors = [];
  tv.on('pageerror', (e) => errors.push(String(e)));
  await tv.goto(`${BASE}/tv.html?room=${roomCode}`);
  return { ctx, tv, errors };
}

/** A fresh room with the host, `names` joined as phones and the TV watching (still in the lobby).
 *  `close()` closes every context. */
async function setupTable(browser, names, settings = {}) {
  const r = await createGame(browser, settings);
  const { pages, contexts, errors: phoneErrors } = await joinPlayers(browser, r.roomCode, names);
  const { ctx: tvCtx, tv, errors: tvErrors } = await openTv(browser, r.roomCode);
  const close = async () => { await tvCtx.close(); await r.hostCtx.close(); for (const c of contexts) await c.close(); };
  return { ...r, names, pages, contexts, phoneErrors, tvCtx, tv, tvErrors, close };
}

/** Start the game, the host draws `gift`, everyone but the opener bids (the first other player 1, the rest pass),
 *  the bids are revealed and the host starts the duel. Returns { p, opener, bidder, spectator }. */
async function bidIntoDuel(host, roomCode, pages, names, gift = 'Duel Gift') {
  await startGame(host, roomCode);
  const turn = await drawGift(host, roomCode, gift);
  const p = await playersByName(roomCode);
  const opener = openerNameOf(turn, p);
  const [bidder, spectator] = names.filter((n) => n !== opener);
  await allBid(pages, opener, { [bidder]: 1 });
  await revealBids(host);
  await clickStartDuel(host);
  return { p, opener, bidder, spectator };
}

/** From a table (`setupTable`): bid into a duel whose game is `gameName`, start it, wait for the arena.
 *  Returns the table plus { p, opener, bidder, spectator }. */
async function toDuel(t, { gift = 'Duel Gift', gameName } = {}) {
  const journey = await bidIntoDuel(t.host, t.roomCode, t.pages, t.names, gift);
  await expect(t.host.getByTestId('duel-game-name')).toContainText(gameName, { timeout: 10000 });
  await startDuelApp(t.host);
  await waitForTurnPhase(t.roomCode, 'minigame_arena');
  return { ...t, ...journey };
}

/** `setupTable` then `toDuel`: the whole way to a running in-app duel game, the TV watching. */
async function toArena(browser, { names, settings = {}, gift, gameName }) {
  return toDuel(await setupTable(browser, names, settings), { gift, gameName });
}

/** Create a game, seat `names`, start it (what the game-flow specs open with). */
async function setupGame(browser, settings = {}, names) {
  const { host, hostCtx, roomCode, errors: hostErrors } = await createGame(browser, settings);
  const { pages, contexts, errors: playerErrors } = await joinPlayers(browser, roomCode, names);
  await startGame(host, roomCode);
  const cleanup = async () => {
    await hostCtx.close();
    for (const c of contexts) await c.close();
  };
  const assertNoPageErrors = () => {
    const all = [...hostErrors, ...playerErrors];
    expect(all, `page errors:\n${all.join('\n')}`).toEqual([]);
  };
  return { host, roomCode, pages, cleanup, close: cleanup, assertNoPageErrors, errors: hostErrors, phoneErrors: playerErrors };
}

/** The Game Lab, three clicks: open it, pick `gameId`, start. `bots` practice bots are added first,
 *  `without` names are unticked, `mode` (if given) is checked before starting. */
async function labStart(host, gameId, { bots = 0, without = [], mode } = {}) {
  await host.getByTestId('lab-open').click();
  for (let i = 0; i < bots; i++) {
    await host.getByTestId('lab-add-bot').click();
    await expect(host.locator('[data-testid^="lab-player-Bot "]')).toHaveCount(i + 1);
  }
  await host.getByTestId('lab-game').selectOption(gameId);
  for (const n of without) await host.getByTestId(`lab-player-${n}`).setChecked(false);
  if (mode) await expect(host.getByTestId('lab-mode')).toHaveValue(mode);
  await host.getByTestId('lab-start').click();
}

/** The running game's pending deadlines fall due now (an intro, a bell, the doom...). Pass the arena
 *  if the caller has just read it. */
async function dueNow(roomCode, arenaNow) {
  const a = arenaNow === undefined ? await dbGet(roomCode, 'arena') : arenaNow;
  if ((a?.deadlines || []).length) await dbPut(roomCode, 'arena/deadlines', a.deadlines.map((d) => ({ ...d, at: Date.now() })));
}

/** Only the stage deadline falls due now (practice over, the scored round starts). */
const endStage = (roomCode) => dbPut(roomCode, 'arena/deadlines', [{ id: 'stage', at: Date.now() }]);

/** A controller pad pressed the way a thumb does. `pointer` overrides the event's fields (robots need isPrimary). */
const tap = (page, id, pointer = {}) => page.getByTestId(id).dispatchEvent('pointerdown', { pointerId: 1, pointerType: 'touch', ...pointer });

/** A screenshot function that saves to `$<envVar>/<name>.png` when that variable is set (and does nothing otherwise). */
const shotter = (envVar) => async (page, name) => {
  if (process.env[envVar]) await page.screenshot({ path: `${process.env[envVar]}/${name}.png` });
};

/** The running mini-game (server only), and its state. */
const arena = (roomCode) => dbGet(roomCode, 'arena');
const arenaState = async (roomCode) => (await arena(roomCode)).state;

/** The screens' rotating lines (web/src/ui/quips/screenPools.ts) bundled for a test: the app picks one per room and turn,
 *  so a test matches the whole pool and never pins the app to one line. */
let SCREEN_LINES;
function quipPattern(spot, { exact = true } = {}) {
  if (!SCREEN_LINES) {
    const code = require('esbuild').buildSync({ entryPoints: [require('path').join(__dirname, '..', 'web', 'src', 'ui', 'quips', 'screenPools.ts')], bundle: true, format: 'cjs', write: false, logLevel: 'silent' }).outputFiles[0].text;
    const module = { exports: {} };
    new Function('module', 'exports', code)(module, module.exports);
    SCREEN_LINES = module.exports.SCREEN_LINES;
  }
  const lines = SCREEN_LINES[spot];
  if (!lines) throw new Error(`no pool called ${spot}`);
  const esc = (l) => l.replace(/\{name\}/g, '').replace(/\|/g, ' ').trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const any = lines.map(esc).join('|');
  return new RegExp(exact ? `^(?:${any})$` : any);
}

module.exports = {
  fillSetup,
  quipPattern,
  quietNotice,
  openTv, setupTable, bidIntoDuel, toDuel, toArena, setupGame, labStart, dueNow, endStage, tap, shotter, arena, arenaState,
  BASE, PLAYER_BASE, dbGet, dbPut, dbPatch, waitForGame, waitForTurnPhase,
  invariantErrors, assertInvariants,
  createGame, joinPlayers, playersByName, startGame, drawGift, openerNameOf,
  submitBid, allBid, revealBids,
  clickStartDuel, clickStartYieldDuel, startDuelApp, clickStartTiebreakerDuel,
  declareWinner, dismissVerdict, declareTiebreakWinner, settlePartyTie,
  openerKeeps, openerFights, openerYields, skipReprisal, resolveDuel,
};
