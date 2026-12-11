// What-if reward rules for the points model (sim/points.ts): a night priced again under other rules, without
// playing it again. Points change nobody's decisions in the model, so the same duels, games, calls and ties are
// paid another way and the comparison with today's rules is exactly paired.
// A night keeps what this needs: every payment of game points (`lines`: the game, how it was earned, the round of a
// series, who, whether a duelist), every duel (its kind, its two, its winner, who played in its game, every caller's
// two draws), every phone game's scores (`arenas`) and every party game's ranking (`parties`).
// This is the one place in the model where a reward rule is written down, so each rule here is checked against the
// engine: today's rules priced here give the engine's own points to the point (points.test.ts).
import { placeRewards } from '../core/minigames/scoring';
import { callWorth } from '../core/scoring';
import { rng as makeRng, shuffle } from '../core/rng';
import type { PlayerId } from '../core/types';
import type { Night, PayLine, Source } from './points';

/** The reward rules a night can be priced under. */
export interface Rules {
  /** What a correct call is worth at a table of this many. Halves and quarters are kept as they are: a Party Score of
   *  7.5 ranks above 7 and below 8, and nothing is rounded. */
  call: (players: number) => number;
  /** The most correct calls a player is paid for in a night (null: all of them). */
  callCap: number | null;
  /** A call pays only a player who is not playing in that duel's game. */
  callWatchingOnly: boolean;
  /** A best-of-three team game pays the winning team of every round, or only of the round that decides it. */
  series: 'every' | 'deciding';
  /** Ring Toss settling a tie of three or more pays places by score (today it pays nothing there). */
  ringTie: boolean;
  /** Place points and the two duelists. `asNow`: Whack-an-Elf and Sketch-Off pay them, Ring Toss does not; `none`: no
   *  placing game pays a duelist (the places go to the next best); `all`: every placing game does. A tied bid's party
   *  game has no duelists and is left as it is. */
  duelistPlaces: 'asNow' | 'none' | 'all';
  /** The player who starts a Reprisal has the point for fighting it. */
  reprisalStarter: boolean;
  /** Points to a duel's winner on top of the point for fighting. */
  winBonus: number;
  /** Calls pay by place, not each: at the end the players are ranked by correct calls (the calls table) and a place
   *  in it pays points down a ladder. `call` and `callCap` then pay nothing of their own (a cap still limits the
   *  calls that count towards a place). Null: a call pays as `call` says. */
  callLadder: CallLadder | null;
}
/** A calls table's pay. */
export interface CallLadder {
  /** The points for first place, second place and so on, at a table of this many. */
  places: (players: number) => number[];
  /** Callers level on correct calls. `share`: they share the better place and each takes its full points (as
   *  `placeRewards` does in the games); `split`: they share the points of the places they span, equally; `lots`: a
   *  draw puts them in order, one to a place. */
  ties: 'share' | 'split' | 'lots';
  /** The fewest correct calls that are paid a place (never fewer than 1: nobody is paid for none). */
  min: number;
}
/** The rules the engine pays by. */
export const TODAY: Rules = { call: callWorth, callCap: null, callWatchingOnly: false, series: 'every', ringTie: false, duelistPlaces: 'asNow', reprisalStarter: true, winBonus: 0, callLadder: null };

/** Every score in the model is a whole number of these parts of a point: the halves and quarters of a repriced call,
 *  and the equal shares of a calls-table place split between up to sixteen level callers (720720 is the least number
 *  that 1 to 16 all divide). */
export const PARTS = 720720;
/** A number of points as the nearest whole number of parts. Two sums that are equal as fractions (2 + 1/3 and
 *  1 + 4/3) come out as the very same number, so a level score is level whatever order it was added up in. Whole
 *  numbers, halves and quarters are untouched. */
export const exact = (points: number): number => Math.round(points * PARTS) / PARTS;

/** The place points every placing game pays (party.ts `PLACE_POINTS`, Ring Toss's `spectatorRewards`). */
export const LADDER = [3, 2, 1];

type Paid = Pick<PayLine, 'use' | 'at' | 'game' | 'kind' | 'round' | 'id' | 'points'>;

/** The night's game points under the rules, as payment lines. Under today's rules: the engine's own, untouched. */
export function gameLines(night: Night, rules: Rules): Paid[] {
  let lines: Paid[] = night.lines;
  const here = (id: PlayerId) => night.ids.includes(id);
  // a series pays only the round that decides it
  if (rules.series === 'deciding') lines = lines.filter((l) => !(l.use === 'duel' && l.kind === 'team' && l.round < (night.duels[l.at]?.rounds ?? 1)));
  // no placing game pays a duelist: Whack-an-Elf and Sketch-Off as a duel pay the three best of the rest
  if (rules.duelistPlaces === 'none') for (const p of night.parties) {
    if (p.use !== 'duel' || p.prize === 'none') continue;
    const duelists = night.duels[p.at].duelists;
    lines = lines.filter((l) => !(l.use === 'duel' && l.at === p.at && l.game === p.type));
    const scorers = p.ranking.filter((id) => (p.scoreOf[id] ?? 0) > 0 && !duelists.includes(id));
    lines = [...lines, ...scorers.slice(0, LADDER.length).map((id, i) => ({ use: p.use, at: p.at, game: p.type, kind: 'place' as const, round: 1, id, points: LADDER[i] }))];
  }
  for (const a of night.arenas) {
    if (a.kind !== 'place' || !a.settled) continue;
    const at = a.use === 'duel' ? a.duel : a.tie!;
    const places = (ids: PlayerId[]): Paid[] => placeRewards(a.scores, ids.filter(here), LADDER, '').map((r) => ({ use: a.use, at, game: a.gameId, kind: 'place' as const, round: a.round, id: r.playerId, points: r.points }));
    // every placing game pays a duelist: a game the table plays along with ranks the two with everyone else
    if (rules.duelistPlaces === 'all' && a.mode === 'party_with_duelists' && a.duelists) {
      lines = [...lines.filter((l) => !(l.use === a.use && l.at === at && l.game === a.gameId && l.round === a.round)), ...places(a.participants)];
    }
    // a tie of three or more settled by a game that ranks everyone and recommends nothing
    if (rules.ringTie && a.use === 'tie' && a.mode === 'free_for_all' && !Object.keys(a.rewards).length) lines = [...lines, ...places(a.participants)];
  }
  return lines;
}

/** The right calls a player is paid for: every one, or only those made while watching. */
export function paidCalls(night: Night, rules: Rules, rate: number, accuracy: number): Record<PlayerId, number> {
  const out: Record<PlayerId, number> = Object.fromEntries(night.ids.map((id) => [id, 0]));
  for (const d of night.duels) for (const c of d.callers) {
    if (c.u1 >= rate || c.u2 >= accuracy) continue;
    if (rules.callWatchingOnly && d.players.includes(c.id)) continue;
    out[c.id] += 1;
  }
  if (rules.callCap != null) for (const id of night.ids) out[id] = Math.min(out[id], rules.callCap);
  return out;
}

/** One line of the calls table. */
export interface CallRow { id: PlayerId; right: number; place: number; points: number }
/** The calls table under a ladder, best first: each player's correct calls, their place (level callers share the
 *  better one, except under `lots`, where the draw has parted them) and what the place pays. Everyone at the table is
 *  in it; a player under the minimum has a place and no points, and takes no points from anyone above them. */
export function callTable(night: Night, rules: Rules, rate: number, accuracy: number): CallRow[] {
  const ladder = rules.callLadder;
  if (!ladder) throw new Error('points: these rules have no calls table');
  const right = paidCalls(night, rules, rate, accuracy), pays = ladder.places(night.ids.length), min = Math.max(1, ladder.min);
  // the draw that parts level callers: the night's own, the same whatever the calls are worked out as
  const drawn = shuffle(night.ids, makeRng(((Math.imul(night.seed ^ 0x6c6f7473, 2654435761) >>> 0) || 1)));
  const order = [...night.ids].sort((a, b) => right[b] - right[a] || (ladder.ties === 'lots' ? drawn.indexOf(a) - drawn.indexOf(b) : 0));
  return order.map((id, i) => {
    const above = order.filter((x) => right[x] > right[id]).length, level = order.filter((x) => right[x] === right[id]).length;
    const place = ladder.ties === 'lots' ? i + 1 : above + 1;
    let points = 0;
    if (right[id] >= min) {
      if (ladder.ties === 'share') points = pays[above] || 0;
      else if (ladder.ties === 'lots') points = pays[i] || 0;
      else points = exact(pays.slice(above, above + level).reduce((s, x) => s + x, 0) / level);
    }
    return { id, right: right[id], place, points };
  });
}

/** Every player's points from calls under the rules: so much a paid call, or their place in the calls table. */
export function callPoints(night: Night, rules: Rules, rate: number, accuracy: number): Record<PlayerId, number> {
  if (rules.callLadder) return Object.fromEntries(callTable(night, rules, rate, accuracy).map((r) => [r.id, r.points]));
  const value = rules.call(night.ids.length);
  return Object.fromEntries(Object.entries(paidCalls(night, rules, rate, accuracy)).map(([id, n]) => [id, n * value]));
}

/** Every player's points by source under the rules, for a call rate and accuracy (the night's own draws). */
export function priced(night: Night, rules: Rules, rate: number, accuracy: number): Record<PlayerId, Partial<Record<Source, number>>> {
  const out: Record<PlayerId, Partial<Record<Source, number>>> = Object.fromEntries(night.ids.map((id) => [id, {}]));
  const add = (id: PlayerId, source: Source, points: number) => { if (points && out[id]) out[id][source] = (out[id][source] || 0) + points; };
  for (const d of night.duels) {
    for (const id of d.duelists) add(id, 'duel', !rules.reprisalStarter && d.kind === 'reprisal' && id === d.duelists[0] ? 0 : 1);
    add(d.winner, 'duel', rules.winBonus);
  }
  for (const [id, points] of Object.entries(callPoints(night, rules, rate, accuracy))) add(id, 'call', points);
  for (const l of gameLines(night, rules)) add(l.id, `game:${l.game}`, l.points);
  return out;
}
