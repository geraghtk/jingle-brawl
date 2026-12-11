// The snowboard cross knockout: who rides which heat, who goes through, who stands on the podium. Two teams
// (sizes within one of each other) ride as one field. Round one cuts the field to two finalists (4 or 5
// entrants: two heats, the winners) or four semi-finalists (6 to 8: two heats, the top two of each; 9 to 16:
// three or four heats, the winners and the fastest loser where there are three); the semis and the final are
// pairs. Two or three entrants ride one final. A heat ranks finishers by time, then riders who did not finish by metres, then riders who did
// not start; a dead level goes to the lower lot, drawn once at the start. Pure: no DOM, no clock.
import { shuffle } from '../../rng';
import type { Rng } from '../../rng';
import type { PlayerId } from '../../types';
import type { Team } from '../engines/teams';

export type RoundName = 'round1' | 'semi' | 'final';
/** `heats`: rider count per heat. `through`: the places of each heat that go on (1: its winner; 2: its top two;
 *  in the final, the one who takes it). `fastestLosers`: places beyond those, by time across the round. */
export interface PlanRound { name: RoundName; heats: number[]; through: number; fastestLosers: number }
export interface BracketPlan { rounds: PlanRound[]; races: number }
export const MIN_ENTRANTS = 2, MAX_ENTRANTS = 16;

/** `ms`: race time from the gate drop, only for a rider who finished in the window. `m`: metres ridden. */
export interface Ride { id: PlayerId; ms?: number; m: number; dns?: boolean }
export interface HeatLine { id: PlayerId; place: number; ms?: number; m: number; dns?: true }
export type Lots = Record<PlayerId, number>;
export interface EventRound { name: RoundName; heats: HeatLine[][] }
export interface BracketEvent { rounds: EventRound[] }

/** `n` riders into `h` heats, the bigger heats first. */
const split = (n: number, h: number) => Array.from({ length: h }, (_, i) => Math.floor(n / h) + (i < n % h ? 1 : 0));

/** A plan's round as stored or sent: an empty list and a zero do not travel, and a heat always sends someone on. */
export function wholeRound(r: Partial<PlanRound> & { name: RoundName }): PlanRound {
  const heats = r.heats as unknown;
  return {
    name: r.name, heats: Array.isArray(heats) ? heats : heats && typeof heats === 'object' ? Object.values(heats as Record<string, number>) : [],
    through: r.through || 1, fastestLosers: r.fastestLosers || 0,
  };
}

/** The rounds for `n` entrants. Two or three: one final. Up to eight: round one is two heats (the bigger first),
 *  above that heats of up to four (ceil(n/4)). Round one fills the final (4 or 5 entrants) or the two semi-finals
 *  (6 and over): each heat sends on as many as divide the places evenly, and what is left over goes to the fastest
 *  losers. Throws a RangeError outside 2..16. */
export function planFor(n: number): BracketPlan {
  if (!Number.isInteger(n) || n < MIN_ENTRANTS || n > MAX_ENTRANTS) {
    throw new RangeError(`snowcross bracket: ${n} entrants (needs ${MIN_ENTRANTS} to ${MAX_ENTRANTS})`);
  }
  const final: PlanRound = { name: 'final', heats: [2], through: 1, fastestLosers: 0 };
  if (n <= 3) return { rounds: [{ ...final, heats: [n] }], races: 1 };
  const h = n <= 8 ? 2 : Math.ceil(n / 4), places = n <= 5 ? 2 : 4, through = Math.floor(places / h);
  const first: PlanRound = { name: 'round1', heats: split(n, h), through, fastestLosers: places - h * through };
  const rounds: PlanRound[] = places === 2 ? [first, final] : [first, { name: 'semi', heats: [2, 2], through: 1, fastestLosers: 0 }, final];
  return { rounds, races: rounds.reduce((s, r) => s + r.heats.length, 0) };
}

/** One seeded draw at the start: every entrant a distinct lot from 1, lower wins a dead level. */
export function drawLots(ids: PlayerId[], rng: Rng): Lots {
  const out: Lots = {};
  shuffle(ids, rng).forEach((id, i) => { out[id] = i + 1; });
  return out;
}

const lotOf = (lots: Lots, id: PlayerId) => lots[id] ?? Infinity;
const band = (r: { ms?: number; dns?: boolean }) => (r.dns ? 2 : r.ms != null ? 0 : 1);
/** Heat order: finished by time, then unfinished by metres, then did not start; lots, then id, for a dead level. */
function byRide(lots: Lots) {
  return (a: Ride, b: Ride) => {
    const ba = band(a), bb = band(b);
    if (ba !== bb) return ba - bb;
    if (ba === 0 && a.ms !== b.ms) return a.ms! - b.ms!;
    if (ba === 1 && a.m !== b.m) return b.m - a.m;
    const la = lotOf(lots, a.id), lb = lotOf(lots, b.id);
    if (la !== lb) return la < lb ? -1 : 1;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  };
}

/** A heat's result, places 1.. with none shared. A walkover (one rider who started) is place 1, with or
 *  without a time; a rider without a time ranks after every finisher wherever riders are compared. */
export function rankHeat(riders: Ride[], lots: Lots): HeatLine[] {
  return [...riders].sort(byRide(lots)).map((r, i) => {
    const line: HeatLine = { id: r.id, place: i + 1, m: r.m };
    if (r.dns) line.dns = true;
    else if (r.ms != null) line.ms = r.ms;
    return line;
  });
}

/** The two teams into round one's heats: each team shuffled with its captain first, team A dealt round-robin
 *  from the first heat forward, team B from the last heat backward, then the heats ordered biggest first (a
 *  stable sort, so the sizes equal plan.rounds[0].heats). With teams within one of each other and at most
 *  floor(n/2) heats, every heat holds both teams and the captains (first heat and last heat) ride apart. */
export function seedRoundOne(teams: Team[], plan: BracketPlan, rng: Rng): PlayerId[][] {
  const sizes = plan.rounds[0].heats, h = sizes.length;
  const heats: PlayerId[][] = sizes.map(() => []);
  teams.forEach((t, k) => {
    const order = [t.captainId, ...shuffle(t.memberIds.filter((id) => id !== t.captainId), rng)];
    order.forEach((id, i) => heats[k === 0 ? i % h : h - 1 - (i % h)].push(id));
  });
  const out = heats.map((ids, i) => ({ ids, i })).sort((a, b) => b.ids.length - a.ids.length || a.i - b.i).map((x) => x.ids);
  if (out.some((ids, i) => ids.length !== sizes[i])) {
    throw new Error(`snowcross bracket: teams of ${teams.map((t) => t.memberIds.length).join('+')} do not fit heats ${sizes.join(',')}`);
  }
  return out;
}

/** The pool ranked: anyone who started before anyone who did not, then heat order, lots for a dead level. */
const best = (pool: HeatLine[], k: number, lots: Lots) => [...pool].sort(byRide(lots)).slice(0, Math.max(0, k)).map((l) => l.id);

/** The `k` fastest riders of a round who did not win their heat (fewer if the round has fewer). */
export function fastestLosers(heats: HeatLine[][], k: number, lots: Lots): PlayerId[] {
  return best(heats.flat().filter((l) => l.place > 1), k, lots);
}

/** Did this line take one of its heat's `through` places? A rider who did not start never does. */
export const placed = (round: Pick<PlanRound, 'through'>, line: HeatLine): boolean => !line.dns && line.place <= (round.through || 1);

/** Who goes through: the top `through` of every heat (the winners in heat order, then the runners-up), then the
 *  fastest losers. A place no starter took (a heat with fewer starters than places, or none) goes to one more
 *  fastest loser; riders who did not start stay in that pool, last. */
export function advancers(round: PlanRound, lines: HeatLine[][], lots: Lots): { ids: PlayerId[]; lucky: PlayerId[] } {
  const through = round.through || 1;
  const top = Array.from({ length: through }, (_, p) => lines.map((h) => h[p]).filter((l) => !!l && placed(round, l)).map((l) => l.id)).flat();
  const k = round.fastestLosers + (lines.length * through - top.length);
  const lucky = best(lines.flat().filter((l) => !top.includes(l.id)), k, lots);
  return { ids: [...top, ...lucky], lucky };
}

/** Pairs for the next round. Two qualifiers: the one pair. Four: of the three pairings, the most cross-team
 *  pairs, then the fewest rematches, then 1v4 2v3, 1v3 2v4, 1v2 3v4, by qualifying order (time, a rider
 *  without a time after every timed one, then metres, then lots, then the order given). Each pair is in
 *  qualifying order. Throws for any other count. (After two heats that send their top two, `crossHeatPairs`
 *  draws the semi-finals instead.) */
export function seedPairs(qualifiers: { id: PlayerId; ms?: number; m: number }[], teamOf: (id: PlayerId) => 'A' | 'B',
  met: (a: PlayerId, b: PlayerId) => boolean, lots: Lots = {}): [PlayerId, PlayerId][] {
  const cmp = byRide(lots);
  const q = qualifiers.map((r, i) => ({ r, i })).sort((a, b) => cmp(a.r, b.r) || a.i - b.i).map((x) => x.r.id);
  if (q.length === 2) return [[q[0], q[1]]];
  if (q.length !== 4) throw new Error(`snowcross bracket: cannot pair ${q.length} qualifiers`);
  const options: [PlayerId, PlayerId][][] = [[[q[0], q[3]], [q[1], q[2]]], [[q[0], q[2]], [q[1], q[3]]], [[q[0], q[1]], [q[2], q[3]]]];
  const score = (ps: [PlayerId, PlayerId][]) => [
    -ps.filter(([a, b]) => teamOf(a) !== teamOf(b)).length,
    ps.filter(([a, b]) => met(a, b)).length,
  ];
  let pick = options[0], s = score(pick);
  for (const o of options.slice(1)) {
    const t = score(o);
    if (t[0] < s[0] || (t[0] === s[0] && t[1] < s[1])) { pick = o; s = t; }
  }
  return pick;
}

/** The semi-finals after two heats that each send their top two: each heat's winner against the other heat's
 *  runner-up, whatever the teams, so the two winners can meet only in the final (when those pairs are both
 *  team-mates, the final is then one team against the other). Null when the round is not that shape, or a place
 *  went to a fastest loser. Each pair in qualifying order, the first heat's winner's pair first. */
export function crossHeatPairs(round: PlanRound, lines: HeatLine[][], lots: Lots = {}): [PlayerId, PlayerId][] | null {
  if ((round.through || 1) !== 2 || lines.length !== 2) return null;
  const [x, y] = lines.map((h) => h.slice(0, 2));
  if (x.length < 2 || y.length < 2 || [...x, ...y].some((l) => !placed(round, l))) return null;
  const cmp = byRide(lots);
  const pair = (p: HeatLine, q: HeatLine): [PlayerId, PlayerId] => (cmp(p, q) <= 0 ? [p.id, q.id] : [q.id, p.id]);
  return [pair(x[0], y[1]), pair(y[0], x[1])];
}

/** The next round's pairs from a round's results: the draw across two heats (`crossHeatPairs`) where the round has
 *  that shape, else `seedPairs` over those who went through. */
export function nextPairs(round: PlanRound, lines: HeatLine[][], through: PlayerId[], teamOf: (id: PlayerId) => 'A' | 'B',
  met: (a: PlayerId, b: PlayerId) => boolean, lots: Lots = {}): [PlayerId, PlayerId][] {
  const cross = crossHeatPairs(round, lines, lots);
  if (cross) return cross;
  const ride = (id: PlayerId) => { const l = lines.flat().find((x) => x.id === id)!; return { id, m: l.m, ...(l.ms != null ? { ms: l.ms } : {}) }; };
  return seedPairs(through.map(ride), teamOf, met, lots);
}

/** Gold and silver from the final. Bronze: the faster losing semi-finalist; with no semis (4 or 5 entrants) the
 *  fastest round-one loser; in a final of three, its third. Up to three ids, none before the final is ridden. */
export function podium(event: BracketEvent, lots: Lots): PlayerId[] {
  const final = event.rounds.find((r) => r.name === 'final')?.heats[0];
  if (!final) return [];
  const top = final.slice(0, 3).map((l) => l.id);
  if (top.length >= 3) return top;
  const semi = event.rounds.find((r) => r.name === 'semi'), r1 = event.rounds.find((r) => r.name === 'round1');
  const third = semi ? fastestLosers(semi.heats, 1, lots) : r1 ? fastestLosers(r1.heats, 1, lots) : [];
  return [...top, ...third.filter((id) => !top.includes(id))];
}

/** Everyone ranked 1..N: the podium, then by the last round reached (later first), then by that ride (time,
 *  metres, did not start last, lots). */
export function placings(event: BracketEvent, lots: Lots): { playerId: PlayerId; rank: number }[] {
  const top = podium(event, lots);
  const last = new Map<PlayerId, { round: number; line: HeatLine }>();
  event.rounds.forEach((r, round) => r.heats.flat().forEach((line) => last.set(line.id, { round, line })));
  const cmp = byRide(lots);
  const rest = [...last.values()].filter((x) => !top.includes(x.line.id))
    .sort((a, b) => b.round - a.round || cmp(a.line, b.line)).map((x) => x.line.id);
  return [...top, ...rest].map((playerId, i) => ({ playerId, rank: i + 1 }));
}
