// Santa, an elf and a reindeer who pop up at game moments with a one-liner.
// Shared by host.html (the TV: table-wide moments) and player.html (only YOUR moments).
//
//   Mascots.observe(gameState, { me })   call on every state change; it diffs against the
//                                        previous call and decides whether anyone pops up.
//   Mascots.say('elf', 'text', opts)     show one directly.
//
// They never block clicks (pointer-events: none) and never lie over the game (each page gives them a
// place: see `place`), one at a time, never about a turn that has passed (ui/mascotQueue.ts), and
// `?mascots=0` turns them off.
// @ts-nocheck — a straight port of mascots.js (DOM-only, no React); typed at its edges.
import { emptyStage, offer, step } from './mascotQueue';
import { MASCOT_LINES } from './quips/mascotPools';
import { chipsText, duelStep, fill, quip, roomSeedOf, turnStep } from './quips/pick';
const OFF = new URLSearchParams(location.search).get('mascots') === '0';

// --- the cast (flat vector, 120×120) ---------------------------------------------
const SVG = {
  santa: `<svg viewBox="0 0 120 120" aria-hidden="true">
    <circle cx="56" cy="70" r="24" fill="#f6c7a6"/>
    <path d="M28 72 C30 106 82 106 84 72 C76 86 66 90 56 90 C46 90 36 86 28 72 Z" fill="#fff"/>
    <path d="M40 80 C46 74 52 76 56 80 C60 76 66 74 72 80 C66 86 60 84 56 82 C52 84 46 86 40 80 Z" fill="#f1f1f1" stroke="#e2e2e2"/>
    <circle cx="47" cy="66" r="3" fill="#2b2b2b"/><circle cx="65" cy="66" r="3" fill="#2b2b2b"/>
    <circle cx="40" cy="74" r="4" fill="#f4a3a3" opacity=".7"/><circle cx="72" cy="74" r="4" fill="#f4a3a3" opacity=".7"/>
    <circle cx="56" cy="74" r="4" fill="#e8908a"/>
    <path d="M26 52 C30 18 74 8 96 30 L104 50 Z" fill="#d7263d"/>
    <circle cx="104" cy="54" r="9" fill="#fff"/>
    <rect x="20" y="46" width="72" height="14" rx="7" fill="#fff"/>
  </svg>`,
  elf: `<svg viewBox="0 0 120 120" aria-hidden="true">
    <path d="M30 70 L12 58 L32 82 Z" fill="#f2c1a0"/><path d="M88 70 L106 58 L86 82 Z" fill="#f2c1a0"/>
    <circle cx="59" cy="76" r="25" fill="#f8d2b5"/>
    <circle cx="50" cy="72" r="3" fill="#2b2b2b"/><circle cx="68" cy="72" r="3" fill="#2b2b2b"/>
    <path d="M49 84 C54 90 64 90 69 84" stroke="#b5533c" stroke-width="3" fill="none" stroke-linecap="round"/>
    <circle cx="44" cy="81" r="4" fill="#f4a3a3" opacity=".7"/><circle cx="74" cy="81" r="4" fill="#f4a3a3" opacity=".7"/>
    <path d="M30 56 C34 24 60 10 92 6 C80 20 82 36 86 56 Z" fill="#1f9d55"/>
    <circle cx="92" cy="8" r="6" fill="#f6c343"/>
    <rect x="28" y="50" width="62" height="12" rx="6" fill="#d7263d"/>
  </svg>`,
  reindeer: `<svg viewBox="0 0 120 120" aria-hidden="true">
    <g stroke="#7a4b24" stroke-width="5" stroke-linecap="round" fill="none">
      <path d="M44 40 C38 26 30 18 22 10 M34 26 L20 26 M40 32 L30 40"/>
      <path d="M76 40 C82 26 90 18 98 10 M86 26 L100 26 M80 32 L90 40"/>
    </g>
    <ellipse cx="34" cy="50" rx="10" ry="6" fill="#a8693a" transform="rotate(-25 34 50)"/>
    <ellipse cx="86" cy="50" rx="10" ry="6" fill="#a8693a" transform="rotate(25 86 50)"/>
    <path d="M38 50 C38 34 82 34 82 50 L80 84 C78 102 42 102 40 84 Z" fill="#b97a45"/>
    <ellipse cx="60" cy="88" rx="17" ry="13" fill="#e2b98f"/>
    <circle cx="50" cy="60" r="3.5" fill="#2b2b2b"/><circle cx="70" cy="60" r="3.5" fill="#2b2b2b"/>
    <circle cx="60" cy="82" r="8" fill="#e23b3b"/><circle cx="57" cy="79" r="2.5" fill="#ff9c9c"/>
  </svg>`,
};
const NAMES = { santa: 'Santa', elf: 'Jingles the Elf', reindeer: 'Rudy' };

const css = `
  .mascot { pointer-events: none; display: flex; align-items: center; gap: 10px; box-sizing: border-box; max-width: 100%; opacity: 0;
    transform: translateY(10px) scale(.96); transition: transform .35s cubic-bezier(.34,1.56,.64,1), opacity .25s ease-out; }
  .mascot.up { opacity: 1; transform: none; }
  .mascot svg { flex: none; width: var(--mascot-size, 60px); height: var(--mascot-size, 60px); display: block; filter: drop-shadow(0 4px 8px rgba(0,0,0,.2)); }
  .mascot .bubble { flex: 0 1 auto; min-width: 0; padding: 8px 12px; border-radius: 14px; border-bottom-left-radius: 4px; overflow-wrap: anywhere;
    background: #fff; color: #161a26; font: 600 var(--mascot-font, 14px)/1.3 system-ui, sans-serif; box-shadow: 0 0 0 2px #1d2a3a, 0 4px 0 rgba(29,42,58,.15); }
  .mascot .bubble b { display: block; font-size: .7em; letter-spacing: .14em; text-transform: uppercase; color: #8a90a2; margin-bottom: 2px; }
  .mascot.hop svg { animation: mascotHop .5s ease-in-out 2; }
  @keyframes mascotHop { 50% { transform: translateY(-8px) rotate(-4deg); } }
  .mascot-kick { animation: mascotKick .45s ease-in-out; }
  @keyframes mascotKick { 20% { transform: translateX(-10px) rotate(-.6deg); } 50% { transform: translateX(8px) rotate(.4deg); } 80% { transform: translateX(-4px); } }
  /* a page's own place for them (in the flow of the page: it takes room, it never lies over anything) */
  [data-mascot-slot]:empty { display: none; }
  [data-mascot-slot] .mascot { margin: 0 2px 12px; }
  /* the TV: the empty stretch of the top bar, measured (below every full-screen layer) */
  .mascot.tv { position: fixed; z-index: 5; margin: 0; }
  .mascot.tv .bubble { padding: .35em .8em; border-radius: .9em; border-bottom-left-radius: .25em; line-height: 1.22; max-height: 100%; overflow: hidden; box-sizing: border-box; }
  .mascot.tv .bubble b { display: none; }
`;

// --- where one goes, and when ----------------------------------------------------
// Never over the game: a page gives them a place in its own flow (`data-mascot-slot`: the phone under its
// header, the console under the turn panel), and on the TV they stand in the empty stretch of the top bar,
// measured each time. With no free place the line is dropped. Which line is up and which waits is
// ui/mascotQueue.ts (a line about a turn that has passed never shows).
let stage = emptyStage();
let turnNo = 0;
let timer = null;
let shown = null; // the bubble's element

function mount() {
  if (document.getElementById('mascot-style')) return;
  const style = document.createElement('style');
  style.id = 'mascot-style';
  style.textContent = css;
  document.head.appendChild(style);
}

/** Where a bubble may go on this page right now (null: nowhere, so nobody speaks). */
function place() {
  const slot = document.querySelector('[data-mascot-slot]');
  if (slot) return { slot };
  return null;
}

function clear() { if (shown) { shown.remove(); shown = null; } }

/**
 * Show `who` saying `text`. opts: { hop, kick: Element, chatter }.
 * `chatter` lines are flavour: dropped if anyone is talking or waiting. Everything
 * else is a game moment: the bubble that is up gives way to it.
 */
function say(who, text, opts = {}) {
  if (OFF || !SVG[who]) return;
  stage = offer(stage, { who, text, turn: turnNo, at: Date.now(), chatter: !!opts.chatter, opts });
  pump();
}

function pump() {
  clearTimeout(timer);
  const was = stage.showing;
  const r = step(stage, turnNo, Date.now());
  stage = r.stage;
  if (r.hide && shown) {
    // in a page's slot the faded bubble keeps its room until the turn moves on (nothing jumps under a finger)
    const keep = shown.parentElement?.hasAttribute('data-mascot-slot') && was?.turn === turnNo && !r.show;
    shown.classList.remove('up');
    if (!keep) { const gone = shown; shown = null; setTimeout(() => gone.remove(), 300); }
  }
  if (r.show && !show(r.show)) stage = { ...stage, showing: null };
  const again = r.again ?? (stage.queue.length ? 200 : null);
  if (again != null) timer = setTimeout(pump, again + 20);
}

function show({ who, text, opts }) {
  const at = place();
  if (!at) return false;
  mount();
  clear();
  const el = document.createElement('div');
  el.className = `mascot${opts.hop ? ' hop' : ''}`;
  el.dataset.mascot = who;
  el.setAttribute('role', 'status');
  el.innerHTML = `${SVG[who]}<div class="bubble"><b>${NAMES[who]}</b></div>`;
  el.querySelector('.bubble').append(text); // text node: names are user input
  at.slot.appendChild(el);
  shown = el;
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add('up')));
  if (opts.kick instanceof Element) {
    setTimeout(() => { opts.kick.classList.remove('mascot-kick'); void opts.kick.offsetWidth; opts.kick.classList.add('mascot-kick'); }, 450);
  }
  return true;
}

/** The game moved on to another turn or phase: lines about the last one are over. */
function nextTurn() {
  turnNo++;
  if (!stage.showing) clear();   // a faded bubble's room in the page goes with the turn
  pump();
}

// --- what they say -----------------------------------------------------------------
// The lines are data (ui/quips/mascotPools.ts), one pool per moment, in the voices of Santa (knowing, judgy,
// dad jokes), Rudy (dramatic, loves the Misfit pile) and Jingles the Elf (overworked, a gossip). A moment
// walks its pool in the room's own order (ui/quips/pick.ts), one line further each time it comes round, so a
// table hears every line of a pool before any is said again.
const LINES = MASCOT_LINES;
const used = {};   // moment -> how many times this screen has said it (starts where the night already is)
const line = (moment, x, game, salt = '') => {
  const pool = LINES[moment];
  const n = used[moment] ?? (game ? turnStep(game) + duelStep(game) : 0);
  used[moment] = n + 1;
  const text = quip(pool, `${roomSeedOf(game || {})}|mascot|${moment}|${salt}`, n);
  return fill(text, { name: typeof x === 'string' ? x : undefined, chips: typeof x === 'number' ? chipsText(x) : undefined });
};

// --- reacting to the game ----------------------------------------------------------
let prev = null;
let idleTimer = null;
let idleKey = null;

function observe(state, { me } = {}) {
  if (OFF || !state) return;
  const snap = {
    phase: state.phase,
    turn: state.currentTurn ? { ...state.currentTurn } : null,
    misfits: Object.values(state.gifts || {}).filter((g) => g.ownerId === 'misfit').length,
    players: state.players || {},
  };
  const was = prev;
  prev = snap;
  if (!was) return; // first call: just remember where we are (no pop-ups on page load/rejoin)
  const t = snap.turn;
  const pt = was.turn;
  const name = (id) => snap.players[id]?.name || 'someone';
  const turnChanged = t?.phase !== pt?.phase || t?.giftId !== pt?.giftId;
  if (turnChanged || snap.phase !== was.phase) nextTurn();   // before anything is said about the new one
  if (me) return observePhone(snap, was, me, turnChanged, name, state);

  if (was.phase === 'lobby' && snap.phase === 'main') say('santa', line('start', undefined, state), { hop: true });
  if (was.phase !== 'endgame' && snap.phase === 'endgame') say('santa', line('endgame', undefined, state), { hop: true });
  if (was.phase !== 'ended' && snap.phase === 'ended') say('santa', line('ended', undefined, state), { hop: true });
  if (snap.misfits > was.misfits) say('reindeer', line('misfit', undefined, state));
  if (!t || !turnChanged) return idle(snap, state);

  // (the newest line is the one that shows: the tax first, so a Reprisal or a Gambit is what is said)
  if (pt?.phase === 'duel' && (pt.tax || 0) > 0 && t.phase !== 'duel') say('santa', line('tax', pt.tax, state));
  if (t.phase === 'bidding' && Math.random() < 0.3) say('elf', line('bidding', undefined, state), { chatter: true });
  if (t.phase === 'reveal') {
    const bids = Object.values(t.bids || {}).filter((b) => b.amount > 0).map((b) => b.amount);
    const top = Math.max(0, ...bids);
    if (!bids.length) say('elf', line('noBids', name(t.openerId), state));
    else if (bids.filter((b) => b === top).length >= 2) say('reindeer', line('tie', undefined, state), { hop: true });
    else if (top >= 4) say('santa', line('bigBid', top, state), { chatter: true });
  }
  if (t.phase === 'duel' && t.isGambit) say('elf', line('gambit', name(t.challengerId), state));
  if (t.phase === 'reprisal') {
    say('reindeer', line('reprisal', name(t.reprisalPlayerId), state), {
      hop: true, kick: document.querySelector('#turn-panel, .turn-panel, main'),
    });
  }
  idle(snap, state);
}

/** Phones: only the player's own big moments. */
function observePhone(snap, was, me, turnChanged, name, state) {
  const t = snap.turn;
  if (!t || !turnChanged) return;
  if (t.phase === 'bidding' && t.openerId === me) say('santa', line('phoneOpener', undefined, state, me));
  if (t.phase === 'reprisal' && t.reprisalPlayerId === me) say('reindeer', line('phoneReprisal', undefined, state, me), { hop: true });
  if (t.phase === 'endgame_choice' && t.activePlayerId === me) say('elf', line('phoneEndgame', undefined, state, me));
}

/** The elf nudges if bidding sits still for a while. */
function idle(snap, state) {
  const t = snap.turn;
  const key = t?.phase === 'bidding' ? `${t.giftId}|${Object.keys(t.bids || {}).length}` : null;
  if (key === idleKey) return;
  idleKey = key;
  clearTimeout(idleTimer);
  if (key) idleTimer = setTimeout(() => say('elf', line('idle', undefined, state), { chatter: true }), 30000);
}


export { say, observe, line, SVG as svg, LINES as lines };
