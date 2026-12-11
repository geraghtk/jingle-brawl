// Rebalancing the points economy: the reward rules that could change (points-rules.ts), what each does to the same
// nights, a target to judge them by, and the smallest set of changes that meets it. `npm run analyze:points` prints
// it (points-report.ts, section 9).
import { callsAt, decides, mean, mvps, scores, summarize } from './points';
import type { Lens, Night, Source } from './points';
import { callPoints, callTable, paidCalls, TODAY } from './points-rules';
import type { CallLadder, Rules } from './points-rules';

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

// ---- the calls table -----------------------------------------------------------------------------------
// Calls stop paying a point each: at the end the players are ranked by correct calls, and a place in that table pays
// Party points down a ladder, as a placing game does. A family of options of its own (`LADDER_OPTIONS`), kept out of
// `OPTIONS` so the search through packages stays the size it is; the report tries each alone and with `once`.

/** A ladder: what the places pay at a table of this many, and how a person would say it. */
export interface LadderShape { key: string; label: string; says: string; places: (players: number) => number[] }
const fixed = (places: number[]): LadderShape => ({
  key: places.join(''), label: places.join(' / '), places: () => places,
  says: `The top ${places.length} places in the calls table take ${places.slice(0, -1).join(', ')} and ${places[places.length - 1]} points.`,
});
/** `paid` places, the last worth 1 and each place above it 1 more. */
export const stepped = (paid: number): number[] => Array.from({ length: Math.max(0, paid) }, (_, i) => paid - i);
export const LADDERS: LadderShape[] = [
  fixed([3, 2, 1]), fixed([5, 3, 1]), fixed([4, 3, 2, 1]), fixed([6, 4, 2]),
  { key: 'third', label: 'the top third, 1 a step', places: (n) => stepped(Math.round(n / 3)), says: 'The top third of the calls table is paid: the last paid place takes 1 point and each place above it 1 more.' },
  { key: 'half', label: 'the top half, 1 a step', places: (n) => stepped(Math.floor(n / 2)), says: 'The top half of the calls table is paid: the last paid place takes 1 point and each place above it 1 more.' },
];
const TIES: Record<CallLadder['ties'], [string, string]> = {
  share: ['level callers each take the place', 'Callers level on correct calls share the better place and each takes its points in full.'],
  split: ['level callers split the places', 'Callers level on correct calls share the points of the places they fill between them, equally.'],
  lots: ['a draw parts level callers', 'A draw puts callers level on correct calls in order.'],
};
const ladderOption = (shape: LadderShape, ties: CallLadder['ties'], min: number): Option => ({
  key: `table:${shape.key}:${ties}:${min}`, dimension: 'calls',
  label: `calls table: ${shape.label}; ${TIES[ties][0]}${min > 1 ? `; at least ${min} right` : ''}`,
  says: `A correct call pays no point of its own: at the end of the game the players are ranked by correct calls. ${shape.says} ${TIES[ties][1]} ${min > 1 ? `Nobody with fewer than ${min} correct calls is paid.` : 'Nobody with no correct call is paid.'}`,
  change: { callLadder: { places: shape.places, ties, min } },
});
/** Every calls table the report tries: each ladder, each way with level callers, and a minimum of 1 or 2 right. */
export const LADDER_OPTIONS: Option[] = LADDERS.flatMap((shape) => (['share', 'split', 'lots'] as const).flatMap((ties) => [1, 2].map((min) => ladderOption(shape, ties, min))));

export const option = (key: string): Option => { const o = [...OPTIONS, ...LADDER_OPTIONS].find((x) => x.key === key); if (!o) throw new Error(`no such option: ${key}`); return o; };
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
  /** Correct calls that pay nothing (past a cap, or made while playing; under a calls table, made by a player whose
   *  place pays nothing), as a share of all correct calls. */
  unpaidCalls: number;
  /** Nights with an MVP who is outside the top three by points from playing (three or more players have more). */
  mvpOutsidePlaying: number;
  /** Points from calls for each correct call made: what a call is worth on average. */
  callWorth: number;
}

const isGame = (s: Source) => s.startsWith('game:');
/** The night's MVP is its best caller, and somebody else has more points from playing. */
export function mvpByCalls(night: Night, lens: Lens = {}): boolean {
  const l = scores(night, lens), m = mvps(l);
  const bestCalls = Math.max(...night.ids.map((id) => l[id].calls)), bestPlay = Math.max(...night.ids.map((id) => l[id].game + l[id].duels));
  return m.length > 0 && m.every((id) => l[id].calls === bestCalls && l[id].game + l[id].duels < bestPlay);
}

/** An MVP of the night is outside the top three by points from playing: three or more players have more. */
export function mvpOutsidePlaying(night: Night, lens: Lens = {}): boolean {
  const l = scores(night, lens), playing = (id: string) => l[id].game + l[id].duels;
  return mvps(l).some((id) => night.ids.filter((x) => playing(x) > playing(id)).length >= 3);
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
  let right = 0, paid = 0, points = 0;
  for (const night of nights) {
    const rate = lens.calls?.rate ?? night.callRate, accuracy = lens.calls?.accuracy ?? night.accuracy;
    const all = callsAt(night, rate, accuracy), kept = lens.rules ? paidCalls(night, lens.rules, rate, accuracy) : all;
    const worth = callPoints(night, lens.rules ?? TODAY, rate, accuracy);   // (no rules: the engine's own, `TODAY`)
    for (const id of night.ids) { right += all[id]; paid += lens.rules?.callLadder ? (worth[id] > 0 ? all[id] : 0) : kept[id]; points += worth[id]; }
  }
  return {
    ...quick(nights, lens), firstToLast: s.spread.firstToLast, sharedMvp: s.spread.sharedMvp, unpaidCalls: right ? 1 - paid / right : 0,
    mvpOutsidePlaying: mean(nights.map((night) => (mvpOutsidePlaying(night, lens) ? 1 : 0))), callWorth: right ? points / right : 0,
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

/** Whether a package caps calls, reprices them, pays them by place, or leaves them be: the runner-up is of another
 *  kind than the pick. */
export const callsKind = (p: Option[]): string => { const o = p.find((x) => x.dimension === 'calls'); return !o ? 'as now' : o.change.callLadder ? 'table' : o.change.callCap != null ? 'cap' : o.change.callWatchingOnly ? 'watching' : 'worth'; };

// ---- the calls table, measured -------------------------------------------------------------------------

const ratesOf = (night: Night, calls?: { rate: number; accuracy: number }) => [calls?.rate ?? night.callRate, calls?.accuracy ?? night.accuracy] as const;
/** The top of the calls table: how many callers are level there. A table's counts are small whole numbers, so they
 *  are level often. `levelAt[k]`: the share of nights with exactly `k` at the top (`0`: nobody called a duel right);
 *  `shared`: two or more; `best`: the top caller's correct calls; `topThree`: nights in which two callers are level
 *  anywhere in the first three places (a 3 / 2 / 1 ladder cannot pay them one place each). */
export function topOfCalls(nights: Night[], calls?: { rate: number; accuracy: number }): { shared: number; levelAt: Record<number, number>; level: number; best: number; topThree: number } {
  const levelAt: Record<number, number> = {};
  let shared = 0, level = 0, best = 0, topThree = 0;
  for (const night of nights) {
    const right = Object.values(callsAt(night, ...ratesOf(night, calls))).sort((a, b) => b - a);
    const top = right[0] ?? 0, k = top > 0 ? right.filter((x) => x === top).length : 0;
    levelAt[k] = (levelAt[k] || 0) + 1 / nights.length;
    if (k > 1) shared += 1;
    level += k; best += top;
    // (a count is in the first three places when fewer than three callers have more)
    if (right.some((x, i) => x > 0 && right.filter((y) => y > x).length < 3 && right.indexOf(x) !== i)) topThree += 1;
  }
  const N = nights.length || 1;
  return { shared: shared / N, levelAt, level: level / N, best: best / N, topThree: topThree / N };
}

/** One end of the table by duels fought. */
export interface CallerLine { duels: number; chances: number; right: number; place: number; top: number; paid: number }
/** What fighting costs a caller: a duelist cannot call their own duel. The night's busiest duelist against its least
 *  busy (several level: their average): duels fought, duels they could call, correct calls, their place in the calls
 *  table (level callers share the better place), how often they are at its top, and how often in its first three
 *  places with a call right. */
export function duelistHandicap(nights: Night[], calls?: { rate: number; accuracy: number }): { busiest: CallerLine; quietest: CallerLine; everyone: CallerLine } {
  const blank = (): CallerLine => ({ duels: 0, chances: 0, right: 0, place: 0, top: 0, paid: 0 });
  const busiest = blank(), quietest = blank(), everyone = blank();
  for (const night of nights) {
    const right = callsAt(night, ...ratesOf(night, calls));
    const fought = (id: string) => night.duels.filter((d) => d.duelists.includes(id)).length;
    const line = (id: string): CallerLine => {
      const place = 1 + night.ids.filter((x) => right[x] > right[id]).length;
      return { duels: fought(id), chances: night.duels.filter((d) => d.callers.some((c) => c.id === id)).length, right: right[id], place, top: place === 1 && right[id] > 0 ? 1 : 0, paid: place <= 3 && right[id] > 0 ? 1 : 0 };
    };
    const lines = night.ids.map(line), most = Math.max(...lines.map((l) => l.duels)), least = Math.min(...lines.map((l) => l.duels));
    const into = (to: CallerLine, group: CallerLine[]) => { for (const k of Object.keys(to) as (keyof CallerLine)[]) to[k] += mean(group.map((l) => l[k])) / nights.length; };
    into(busiest, lines.filter((l) => l.duels === most));
    into(quietest, lines.filter((l) => l.duels === least));
    into(everyone, lines);
  }
  return { busiest, quietest, everyone };
}

/** The calls table's own lines for a night under rules that have one (`callTable`), for the report and the checks. */
export const callsTableOf = (night: Night, rules: Rules, calls?: { rate: number; accuracy: number }) => callTable(night, rules, ...ratesOf(night, calls));
