// One simulator for every mini-game the runtime runs (core/minigames): a game is started, the room's own code
// plays it, and each seat is a simulated person who presses what the game's own `offers()` says a hand would,
// the way that person would: after their own reaction time, sometimes fumbling, sometimes looking away, perhaps
// with their phone dropping out. Nothing here knows any game's rules; a game is known by its id.
//   simGame(...)   one game, from a seed: the same seed and the same people give the same game every time
//   playMany(...)  many games of one kind, summed up, with how sure each share is
//   line(...)      one line of that for a log
// The `*.balance.ts` files beside this hold what the numbers must stay within (`npm run test:balance`), and
// `npm run analyze:game` prints them for any game. A game's own measures live in its own file beside this
// (`gremlin-sim.ts`, `mecha-sim.ts`, `towerproto-sim.ts`), which plays it here with a way of playing
// (`choose`) and a `watch` on every change.
import { BOT_TICK_MS, botMove } from '../core/bots';
import type { BotMind } from '../core/bots';
import { rng as makeRng } from '../core/rng';
import type { Rng } from '../core/rng';
import { apply, NOW, table } from '../core/testkit';
import { Tx } from '../core/tx';
import { assignTeams } from '../core/minigames/engines/teams';
import type { GameResult, MatchMode } from '../core/minigames/contracts';
import { getDef } from '../core/minigames/registry';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, startArena } from '../core/minigames/runtime';
import type { Game, PlayerId } from '../core/types';

/** A simulated person at the table. */
export interface Person {
  /** How long they take to press once there is something to press, in ms (give or take `spread`). */
  react: number;
  /** How much that varies from press to press, 0 (always the same) to 1 (anything from half to one and a half). */
  spread?: number;
  /** The chance a press goes wrong: they fumble it, nothing happens, and they have to react again. */
  slip?: number;
  /** The chance, each second, that they look away from the game, and for how long (ms). */
  lapse?: number; lapseMs?: number;
  /** How well they play, 1 (a beginner) to 5 (an expert): what a game's `offers()` is told (as the bots' skill is). */
  skill?: number;
  /** Their phone drops out of the room at `at` ms into the game, for `for` ms. */
  drop?: { at: number; for: number };
}
/** People a table might be made of. The numbers are estimates, not measurements: nobody has timed real players yet. */
export const PEOPLE = {
  steady: { react: 700, spread: 1, skill: 3 },
  gamer: { react: 380, spread: 0.5, slip: 0.02, skill: 5 },
  adult: { react: 700, spread: 0.8, slip: 0.06, lapse: 0.01, lapseMs: 1500, skill: 3 },
  child: { react: 1100, spread: 1, slip: 0.22, lapse: 0.05, lapseMs: 2500, skill: 2 },
  grandparent: { react: 1500, spread: 0.8, slip: 0.15, lapse: 0.02, lapseMs: 2000, skill: 2 },
  distracted: { react: 900, spread: 1, slip: 0.08, lapse: 0.12, lapseMs: 4000, skill: 3 },
} satisfies Record<string, Person>;
export type PersonName = keyof typeof PEOPLE;
/** Tables by name: the people at them, in order (see `personOf`: both sides of a game get the same people). */
export const TABLES: Record<string, PersonName[]> = {
  steady: ['steady'],
  family: ['adult', 'adult', 'child', 'grandparent', 'child', 'adult', 'distracted', 'gamer'],
  friends: ['adult', 'gamer', 'adult', 'distracted', 'gamer', 'adult'],
  gamers: ['gamer'],
  kids: ['child'],
};

export interface SimOptions {
  gameId: string;
  /** Which way it is played (absent: the game's first, in the order captain_teams, direct_duel, party_with_duelists, free_for_all). */
  mode?: MatchMode;
  /** How many play: a number, or for a team game the two teams' sizes. */
  players: number | [number, number];
  seed: number;
  /** Who is in each seat: a table's name, a list (seat 1, seat 2, ...; shorter lists go round again), or a function
   *  (`place`: the seat's place in its team, the captain 0, else the same as `seat`). */
  people?: keyof typeof TABLES | Person[] | ((seat: number, id: PlayerId, team: 0 | 1 | null, place: number) => Person);
  /** The game's own settings. */
  config?: Record<string, unknown>;
  /** What a seat would press, given what is offered (a way of playing: "never level up", "answers wrong one time in
   *  five"): a few of the offers, or presses of its own; absent: all of them. It is asked when the seat looks (an empty
   *  list: nothing to react to) and again when the hand lands (one of the list is pressed). `at.rng` is the people's dice. */
  choose?: (offers: unknown[], id: PlayerId, team: 0 | 1 | null, at: { game: Game; state: unknown; now: number; rng: Rng }) => unknown[];
  /** Told of every change the game takes: a deadline coming due (no `who`), or a press the room took. */
  watch?: (step: SimStep) => void;
  /** Keep the game's own log (what it said as it went). */
  trace?: boolean;
  /** Give up after this long, in ms of the game's clock (10 minutes). */
  maxMs?: number;
}
/** One change to a game: when, who pressed what (absent for a deadline), and the game's state before and after. */
export interface SimStep { at: number; who?: PlayerId; action?: unknown; before: unknown; after: unknown }
export interface SimGame {
  gameId: string; mode: MatchMode; seed: number;
  /** It ended by itself; how (the result's status and reason). */
  ended: boolean; status: string; reason: string;
  /** Which duelist (or captain) won: 'A' the first seat, 'B' the second; null when it has none (or it did not end resolved). */
  winner: 'A' | 'B' | null;
  winners: PlayerId[]; losers: PlayerId[];
  /** The points the result gave each player (its rewards). */
  rewards: Record<PlayerId, number>;
  /** The game's own result, whole (absent: it never ended). The points model deals these out again (`points-pool.ts`). */
  result?: GameResult;
  /** The game's clock from start to end, ms. */
  ms: number;
  /** What the game itself reported about the match (its result's metrics). */
  metrics: Record<string, unknown>;
  /** The state as it ended (a game's own balance file reads what it needs from it). */
  state: unknown;
  teams: [PlayerId[], PlayerId[]] | null;
  /** Presses that were made, by seat; presses the room refused; fumbles. */
  presses: Record<PlayerId, number>; refused: number; fumbles: number;
  trace?: string[];
}

const MODES: MatchMode[] = ['captain_teams', 'direct_duel', 'party_with_duelists', 'free_for_all'];
/** Who sits in a seat. A named table or a list is dealt so that the two sides are alike: the two duelists are the
 *  list's first person, and in a team game each team gets the same people in the same order (captain first). */
const personOf = (o: SimOptions, seat: number, id: PlayerId, team: 0 | 1 | null, place: number): Person => {
  const p = o.people ?? 'steady';
  if (typeof p === 'function') return p(seat, id, team, place);
  const list = typeof p === 'string' ? TABLES[p].map((n): Person => PEOPLE[n]) : p;
  return list[(team != null ? place : seat < 2 ? 0 : seat - 1) % list.length];
};

/** The game in `game`'s arena, played to its end by simulated people (`simGame` starts one and plays it here; a whole
 *  night plays the one the room started: sim/points.ts). `ids`: who presses, in seat order (a bot filling in on a short
 *  team is one of them, though it is not at the table); `rng` is the game's dice, `who` the people's. */
export function playArena(game: Game, o: {
  ids: PlayerId[]; people: Record<PlayerId, Person>; teamOf: (id: PlayerId) => 0 | 1 | null; rng: Rng; who: Rng;
  choose?: SimOptions['choose']; watch?: SimOptions['watch']; note?: (now: number, plan: { events?: { text: string }[] }) => void; maxMs?: number;
  /** Seats the room itself plays (a short team's bot): each looks every `BOT_TICK_MS`, as the room server has it (core/bots.ts `botMove`). */
  bots?: PlayerId[];
}): { game: Game; now: number; presses: Record<PlayerId, number>; refused: number; fumbles: number } {
  let g = game;
  const r = o.rng, who = o.who, { ids, people, teamOf } = o, note = o.note ?? (() => {});
  const ctx = (now: number) => ({ now, rng: r });
  const pressAt: Record<PlayerId, number> = {}, awayUntil: Record<PlayerId, number> = {}, presses: Record<PlayerId, number> = Object.fromEntries(ids.map((id) => [id, 0]));
  let refused = 0, fumbles = 0, now = NOW;
  const mind: BotMind = {};
  const STEP = 100, maxMs = o.maxMs ?? 600_000;
  for (; now < NOW + maxMs && !arenaOf(g)!.result; now += STEP) {
    // phones that drop out and come back
    for (const id of ids) {
      const d = people[id].drop;
      if (!d) continue;
      const out = now - NOW >= d.at && now - NOW < d.at + d.for;
      if (g.players?.[id] && (g.players[id].connected === false) !== out) g = { ...g, players: { ...g.players, [id]: { ...g.players![id], connected: !out } } };
    }
    for (let i = 0; i < 50 && !arenaOf(g)!.result; i++) {
      const d = [...arenaOf(g)!.deadlines].sort((x, y) => x.at - y.at)[0];
      if (!d || d.at > now) break;
      const plan = arenaDeadline(g, d.id, ctx(d.at)); note(d.at, plan);
      const was = g;
      g = apply(g, plan);
      o.watch?.({ at: d.at, before: arenaOf(was)!.state, after: arenaOf(g)!.state });
    }
    if (arenaOf(g)!.result) break;
    // (which end of the table presses first is tossed for each step: a seat that always pressed first would always be
    // the one seen coming, and taking turns by the clock would hand every whole second to the same seat)
    for (const id of who() < 0.5 ? ids : [...ids].reverse()) {
      const me = people[id];
      if (g.players?.[id]?.connected === false) { delete pressAt[id]; continue; }
      if (me.lapse && now >= (awayUntil[id] || 0) && who() < (me.lapse * STEP) / 1000) { awayUntil[id] = now + (me.lapseMs ?? 2000); delete pressAt[id]; }
      if (now < (awayUntil[id] || 0)) continue;
      if (pressAt[id] != null && now < pressAt[id]) continue;        // (still reacting: they look again when their hand lands)
      const all = arenaOffers(g, id, now, r, me.skill != null ? (Math.min(5, Math.max(1, Math.round(me.skill))) - 1) / 4 : undefined);
      const os = o.choose ? o.choose(all, id, teamOf(id), { game: g, state: arenaOf(g)!.state, now, rng: who }) : all;
      if (!os.length) { delete pressAt[id]; continue; }
      if (pressAt[id] == null) { pressAt[id] = now + me.react * (1 - (me.spread ?? 1) / 2 + (me.spread ?? 1) * who()); continue; }
      delete pressAt[id];
      if (me.slip && who() < me.slip) { fumbles += 1; continue; }
      const action = os[Math.floor(who() * os.length)];
      const plan = arenaAct(g, id, { action }, ctx(now));
      if (plan.error) { refused += 1; continue; }
      note(now, plan); presses[id] += 1;
      const was = g;
      g = apply(g, plan);
      o.watch?.({ at: now, who: id, action, before: arenaOf(was)!.state, after: arenaOf(g)!.state });
    }
    if (o.bots?.length && (now - NOW) % BOT_TICK_MS < STEP && !arenaOf(g)!.result) {
      for (const id of o.bots) {
        const plan = botMove(g, id, { now, rng: makeRng(Math.floor(who() * 2 ** 31) || 1) }, mind);
        if (plan && !plan.error) { note(now, plan); g = apply(g, plan); }
      }
    }
  }
  return { game: g, now, presses, refused, fumbles };
}

/** One game. */
export function simGame(o: SimOptions): SimGame {
  const def = getDef(o.gameId);
  if (!def) throw new Error(`no such game: ${o.gameId}`);
  const mode = o.mode ?? MODES.find((m) => def.supportedModes.includes(m))!;
  const sizes: [number, number] | null = Array.isArray(o.players) ? o.players : mode === 'captain_teams' ? [Math.ceil(o.players / 2), Math.floor(o.players / 2)] : null;
  const n = sizes ? sizes[0] + sizes[1] : mode === 'direct_duel' ? 2 : (o.players as number);
  const r: Rng = makeRng(o.seed), who: Rng = makeRng((o.seed * 2654435761) >>> 0 || 1);   // (the game's dice, and the people's)
  let g: Game = table(n);
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const ids = Object.keys(g.players!), rest = ids.slice(2);
  const teams: [PlayerId[], PlayerId[]] | null = sizes ? [['p1', ...rest.slice(0, sizes[0] - 1)], ['p2', ...rest.slice(sizes[0] - 1)]] : null;
  const teamOf = (id: PlayerId): 0 | 1 | null => (teams ? (teams[0].includes(id) ? 0 : 1) : null);
  const people = Object.fromEntries(ids.map((id, i) => [id, personOf(o, i, id, teamOf(id), teams ? teams[teamOf(id)!].indexOf(id) : i)]));
  const config = teams
    ? { teams: { ...assignTeams(['p1', 'p2'], ids, makeRng(1)), teams: [{ teamId: 'A', captainId: 'p1', memberIds: teams[0] }, { teamId: 'B', captainId: 'p2', memberIds: teams[1] }] }, ...(o.config || {}) }
    : o.config;
  const trace: string[] = [];
  const note = (now: number, plan: { events?: { text: string }[] }) => { if (o.trace) for (const e of plan.events || []) trace.push(`${((now - NOW) / 1000).toFixed(1).padStart(6)} s  ${e.text}`); };
  const tx = new Tx(g);
  const started = startArena(tx, o.gameId, { mode, participants: ids, ...(mode === 'free_for_all' ? {} : { duelists: ['p1', 'p2'] as [PlayerId, PlayerId] }), config }, { now: NOW, rng: r });
  if (started.error) throw new Error(started.error);
  const first = tx.plan(); note(NOW, first);
  g = apply(g, first);
  const played = playArena(g, { ids, people, teamOf, rng: r, who, choose: o.choose, watch: o.watch, note, maxMs: o.maxMs });
  g = played.game;
  const { now, presses, refused, fumbles } = played;
  const a = arenaOf(g)!, res = a.result;
  const w = res?.status === 'resolved' ? res.duel?.winningDuelistId : undefined;
  return {
    gameId: o.gameId, mode, seed: o.seed, ended: !!res, status: res?.status || 'never ended', reason: res?.reason || 'never ended',
    winner: w === 'p1' ? 'A' : w === 'p2' ? 'B' : null, winners: res?.winners || [], losers: res?.losers || [],
    rewards: Object.fromEntries((res?.rewards || []).map((x) => [x.playerId, x.points])), ms: now - NOW, metrics: (res?.metrics as Record<string, unknown>) || {}, state: a.state, ...(res ? { result: res } : {}),
    teams, presses, refused, fumbles, ...(o.trace ? { trace } : {}),
  };
}

// ---- many games ----------------------------------------------------------------------------------------

/** A share with how sure it is: the 95% interval (Wilson's) for `k` of `n`. */
export interface Share { k: number; n: number; p: number; lo: number; hi: number }
export function share(k: number, n: number): Share {
  if (!n) return { k, n, p: 0, lo: 0, hi: 1 };
  const z = 1.96, p = k / n, d = 1 + (z * z) / n, mid = (p + (z * z) / (2 * n)) / d, half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return { k, n, p, lo: Math.max(0, mid - half), hi: Math.min(1, mid + half) };
}
export interface Played {
  games: number;
  /** Won by the first duelist (or captain), by the second, and with no winner. */
  a: Share; b: Share; none: Share;
  /** Games that never ended by themselves (a simulator giving up is a bug in the game or its `offers`). */
  stuck: number;
  /** The length of a game in seconds: the middle one, and the tenth and ninetieth in a hundred. */
  secs: number; secsLo: number; secsHi: number;
  /** How the games ended: each reason and its share. */
  reasons: Record<string, number>;
  /** Presses a seat a game, presses the room refused (of all tried), and fumbles (of all tried). */
  pressesEach: number; refused: number; fumbled: number;
  all: SimGame[];
}
export type ManyOptions = Omit<SimOptions, 'seed'> & { games: number; from?: number };

export function summarize(all: SimGame[]): Played {
  const n = all.length, count = (f: (g: SimGame) => boolean) => all.filter(f).length;
  const secs = all.map((g) => g.ms / 1000).sort((x, y) => x - y), at = (q: number) => secs[Math.min(n - 1, Math.floor(n * q))] ?? 0;
  const reasons: Record<string, number> = {};
  for (const g of all) reasons[g.reason] = (reasons[g.reason] || 0) + 1 / n;
  const pressed = all.reduce((s, g) => s + Object.values(g.presses).reduce((m, x) => m + x, 0), 0), seats = all.reduce((s, g) => s + Object.keys(g.presses).length, 0) || 1;
  const refused = all.reduce((s, g) => s + g.refused, 0), fumbles = all.reduce((s, g) => s + g.fumbles, 0), tried = pressed + refused + fumbles || 1;
  return {
    games: n, a: share(count((g) => g.winner === 'A'), n), b: share(count((g) => g.winner === 'B'), n), none: share(count((g) => !g.winner), n), stuck: count((g) => !g.ended),
    secs: at(0.5), secsLo: at(0.1), secsHi: at(0.9), reasons, pressesEach: pressed / seats, refused: refused / tried, fumbled: fumbles / tried, all,
  };
}
/** `games` games of one kind, from seeds `from`, `from + 1`, ... */
export function playMany(o: ManyOptions): Played {
  const { games, from = 1, ...one } = o;
  return summarize(Array.from({ length: games }, (_, i) => simGame({ ...one, seed: from + i })));
}

const pc = (x: number) => `${Math.round(x * 100)}%`;
/** A share as it is said: `52% (44 to 60)`. */
export const said = (s: Share) => `${pc(s.p)} (${Math.round(s.lo * 100)} to ${Math.round(s.hi * 100)})`;
/** One line for a set of games. */
export function line(label: string, r: Played): string {
  const top = Object.entries(r.reasons).sort((x, y) => y[1] - x[1]).slice(0, 3).map(([k, x]) => `${pc(x)} ${k}`).join('; ');
  return `${label.padEnd(46)} A ${said(r.a).padEnd(17)} B ${said(r.b).padEnd(17)} none ${pc(r.none.p).padEnd(4)}| ${r.secs.toFixed(0)} s (${r.secsLo.toFixed(0)} to ${r.secsHi.toFixed(0)}) | ${r.pressesEach.toFixed(1)} presses a seat${r.stuck ? ` | ${r.stuck} STUCK` : ''} | ${top}`;
}
/** Say a set of games in the run's log, and hand it back. */
export function say(label: string, r: Played): Played { console.log(line(label, r)); return r; }

/** A rules number changed by its path (`rules.units.brute.hp`), for trying a game with one number different. */
export function withNumber(config: Record<string, unknown> | undefined, path: string, value: unknown): Record<string, unknown> {
  const out: Record<string, unknown> = JSON.parse(JSON.stringify(config || {}));
  const keys = path.split('.');
  let at: Record<string, unknown> = out;
  for (const k of keys.slice(0, -1)) { if (typeof at[k] !== 'object' || at[k] == null) at[k] = {}; at = at[k] as Record<string, unknown>; }
  at[keys[keys.length - 1]] = value;
  return out;
}
