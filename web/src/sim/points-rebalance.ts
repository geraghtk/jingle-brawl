// Rebalancing the points economy: the reward rules that could change (points-rules.ts), what each does to the same
// nights, a target to judge them by, and the smallest set of changes that meets it. `npm run analyze:points` prints
// it (points-report.ts, section 9).
import { callsAt, decides, mean, mvps, scores, summarize } from './points';
import type { Lens, Night, Source } from './points';
import { paidCalls, TODAY } from './points-rules';
import type { Rules } from './points-rules';

/** What one change is about. A package takes at most one option from each. */
export type Dimension = 'calls' | 'series' | 'ring tie' | 'duelists' | 'fighting';
export interface Option {
  key: string;
  dimension: Dimension;
  /** The row's name in a table. */
  label: string;
  /** The rule as a person would say it. */
  says: string;
  change: Partial<Rules>;
}

const capped = (n: number): Option => ({ key: `cap${n}`, dimension: 'calls', label: `calls: at most ${n} paid a night`, says: `A player is paid for at most ${n} correct calls in a night.`, change: { callCap: n } });
/** Every single change the report tries. */
export const OPTIONS: Option[] = [
  { key: 'half', dimension: 'calls', label: 'calls: half a point', says: 'A correct call is worth half a point.', change: { call: () => 0.5 } },
  { key: 'half9', dimension: 'calls', label: 'calls: half a point at 9 or more players', says: 'A correct call is worth half a point at a table of 9 or more.', change: { call: (n) => (n >= 9 ? 0.5 : 1) } },
  { key: 'half9quarter13', dimension: 'calls', label: 'calls: half a point at 9 or more, a quarter at 13 or more', says: 'A correct call is worth half a point at a table of 9 to 12 and a quarter of a point at 13 or more.', change: { call: (n) => (n >= 13 ? 0.25 : n >= 9 ? 0.5 : 1) } },
  { key: 'halfQuarter13', dimension: 'calls', label: 'calls: half a point, a quarter at 13 or more', says: 'A correct call is worth half a point, and a quarter of a point at a table of 13 or more.', change: { call: (n) => (n >= 13 ? 0.25 : 0.5) } },
  { key: 'halfQuarter9', dimension: 'calls', label: 'calls: half a point, a quarter at 9 or more', says: 'A correct call is worth half a point, and a quarter of a point at a table of 9 or more.', change: { call: (n) => (n >= 9 ? 0.25 : 0.5) } },
  ...[3, 4, 5, 6, 8].map(capped),
  { key: 'watching', dimension: 'calls', label: 'calls: only while watching', says: 'A correct call pays only a player who is not playing in that duel\'s game.', change: { callWatchingOnly: true } },
  { key: 'once', dimension: 'series', label: 'team series: only the deciding round pays', says: 'In a best-of-three team game only the round that decides it pays its winning team.', change: { series: 'deciding' } },
  { key: 'ringTie', dimension: 'ring tie', label: 'Ring Toss pays 3 / 2 / 1 settling a tie of three or more', says: 'Ring Toss pays 3, 2, 1 by score when it settles a tie of three or more.', change: { ringTie: true } },
  { key: 'noDuelists', dimension: 'duelists', label: 'no placing game pays a duelist', says: 'In Whack-an-Elf and Sketch-Off the two duelists take no place points: the places go to the next best.', change: { duelistPlaces: 'none' } },
  { key: 'allDuelists', dimension: 'duelists', label: 'every placing game pays a duelist', says: 'In Ring Toss the two duelists are placed with everyone else and can take place points.', change: { duelistPlaces: 'all' } },
  { key: 'noReprisal', dimension: 'fighting', label: 'no point for starting a Reprisal', says: 'The player who starts a Reprisal gets no point for fighting it (their opponent does).', change: { reprisalStarter: false } },
  { key: 'winBonus', dimension: 'fighting', label: 'a duel\'s winner takes 1 more', says: 'The winner of a duel takes 2 points for it and the loser 1.', change: { winBonus: 1 } },
];
export const option = (key: string): Option => { const o = OPTIONS.find((x) => x.key === key); if (!o) throw new Error(`no such option: ${key}`); return o; };
/** The rules with these changes made. */
export const rulesWith = (options: Option[]): Rules => Object.assign({}, TODAY, ...options.map((o) => o.change));

/** Every package of up to `most` changes: none or one option from each dimension. The first is today's rules. */
export function packages(options: Option[] = OPTIONS, most = 3): Option[][] {
  let out: Option[][] = [[]];
  for (const d of [...new Set(options.map((o) => o.dimension))]) {
    out = out.flatMap((p) => [p, ...(p.length < most ? options.filter((o) => o.dimension === d).map((o) => [...p, o]) : [])]);
  }
  return out.sort((a, b) => a.length - b.length);
}

// ---- measures ------------------------------------------------------------------------------------------

/** The three places a point comes from. */
export interface Shares { fighting: number; calls: number; games: number }
export interface Measures {
  /** A player's mean Party Score for a night. */
  score: number;
  /** A player's points a night by source, and each as a share of all points. */
  points: Shares;
  shares: Shares;
  /** The share from playing: games and fighting, against calls. */
  playing: number;
  /** Nights whose MVP has the most points from calls while somebody else has more points from playing. */
  byCalls: number;
  /** Nights whose MVP changes when a source is taken away from everybody. */
  mvpWithout: Shares;
  firstToLast: number;
  sharedMvp: number;
  /** Correct calls that pay nothing (past a cap, or made while playing), as a share of all correct calls. */
  unpaidCalls: number;
}

const isGame = (s: Source) => s.startsWith('game:');
/** The night's MVP is its best caller, and somebody else has more points from playing. */
export function mvpByCalls(night: Night, lens: Lens = {}): boolean {
  const l = scores(night, lens), m = mvps(l);
  const bestCalls = Math.max(...night.ids.map((id) => l[id].calls)), bestPlay = Math.max(...night.ids.map((id) => l[id].game + l[id].duels));
  return m.length > 0 && m.every((id) => l[id].calls === bestCalls && l[id].game + l[id].duels < bestPlay);
}

/** Where the points come from, and how often the best caller is the MVP over the best player (the figures a target
 *  is judged on). */
export function quick(nights: Night[], lens: Lens = {}): Pick<Measures, 'score' | 'points' | 'shares' | 'playing' | 'byCalls'> {
  const s = summarize(nights, lens);
  const fighting = s.bySource.duel || 0, calls = s.bySource.call || 0, games = s.total - fighting - calls;
  const of = (x: number) => (s.total ? x / s.total : 0);
  return {
    score: s.total, points: { fighting, calls, games }, shares: { fighting: of(fighting), calls: of(calls), games: of(games) }, playing: of(fighting + games),
    byCalls: mean(nights.map((night) => (mvpByCalls(night, lens) ? 1 : 0))),
  };
}
/** Everything the report says about a set of nights under a lens. */
export function measure(nights: Night[], lens: Lens = {}): Measures {
  const s = summarize(nights, lens);
  const without = (f: (x: Source) => boolean) => decides(nights, f, lens).mvp;
  let right = 0, paid = 0;
  for (const night of nights) {
    const rate = lens.calls?.rate ?? night.callRate, accuracy = lens.calls?.accuracy ?? night.accuracy;
    const all = callsAt(night, rate, accuracy), kept = lens.rules ? paidCalls(night, lens.rules, rate, accuracy) : all;
    for (const id of night.ids) { right += all[id]; paid += kept[id]; }
  }
  return {
    ...quick(nights, lens), firstToLast: s.spread.firstToLast, sharedMvp: s.spread.sharedMvp, unpaidCalls: right ? 1 - paid / right : 0,
    mvpWithout: { fighting: without((x) => x === 'duel'), calls: without((x) => x === 'call'), games: without(isGame) },
  };
}
/** How far the economy at one table size is from another's: the three shares' differences, added up (0 to 2). */
export const drift = (a: Pick<Measures, 'shares'>, b: Pick<Measures, 'shares'>): number =>
  Math.abs(a.shares.fighting - b.shares.fighting) + Math.abs(a.shares.calls - b.shares.calls) + Math.abs(a.shares.games - b.shares.games);

// ---- the target ----------------------------------------------------------------------------------------

/** What a balanced points economy is taken to be. A proposal: the owner may set another. */
export const TARGET = {
  /** Playing (games and fighting) is at least this share of all points at every table size. */
  playing: 0.65,
  /** The best caller is the MVP over the best player in at most this share of nights at every table size. */
  byCalls: 0.1,
  /** The bigger tables' shares are within this of the smallest table's (`drift`). */
  drift: 0.2,
};
export interface Verdict { meets: boolean; fails: string[]; drift: Record<number, number>; worstDrift: number }
/** A set of rules judged by the target, from its measures at each table size (the smallest is what the others are
 *  held against). */
export function judge(bySize: Record<number, Pick<Measures, 'shares' | 'playing' | 'byCalls'>>, target = TARGET): Verdict {
  const sizes = Object.keys(bySize).map(Number).sort((a, b) => a - b);
  const fails: string[] = [], drifts: Record<number, number> = {};
  for (const n of sizes) {
    const m = bySize[n];
    if (m.playing < target.playing) fails.push(`playing ${Math.round(m.playing * 100)}% at ${n}`);
    if (m.byCalls > target.byCalls) fails.push(`MVP by calls ${Math.round(m.byCalls * 100)}% at ${n}`);
    if (n !== sizes[0]) { drifts[n] = drift(m, bySize[sizes[0]]); if (drifts[n] > target.drift) fails.push(`drift ${Math.round(drifts[n] * 100)} at ${n}`); }
  }
  return { meets: !fails.length, fails, drift: drifts, worstDrift: Math.max(0, ...Object.values(drifts)) };
}

/** What a correct call would have to be worth at a table for calls to be the share of points they are at the
 *  reference table, everything else paid as it is: `share / (1 - share)` of the other points, over the calls made. */
export const callFactor = (reference: Pick<Measures, 'shares'>, at: Pick<Measures, 'points'>): number =>
  (reference.shares.calls / (1 - reference.shares.calls)) * ((at.points.fighting + at.points.games) / at.points.calls);

/** The call rates and accuracies a set of rules is tried across: from a table that calls little and guesses to one
 *  that always calls and is right three times in four. */
export const CALL_SWEEP: { rate: number; accuracy: number }[] = [0.5, 0.6, 0.75].flatMap((accuracy) => [0.6, 0.85, 1].map((rate) => ({ rate, accuracy })));
/** The verdict on a set of rules for each call rate and accuracy of the sweep. */
export function sweep(base: Record<number, Night[]>, rules: Rules, target = TARGET): { calls: { rate: number; accuracy: number }; bySize: Record<number, ReturnType<typeof quick>>; verdict: Verdict }[] {
  return CALL_SWEEP.map((calls) => {
    const bySize = Object.fromEntries(Object.entries(base).map(([n, nights]) => [n, quick(nights, { rules, calls })]));
    return { calls, bySize, verdict: judge(bySize, target) };
  });
}

/** Whether a package caps calls, reprices them, or leaves them be: the runner-up is of another kind than the pick. */
export const callsKind = (p: Option[]): string => { const o = p.find((x) => x.dimension === 'calls'); return !o ? 'as now' : o.change.callCap != null ? 'cap' : o.change.callWatchingOnly ? 'watching' : 'worth'; };
