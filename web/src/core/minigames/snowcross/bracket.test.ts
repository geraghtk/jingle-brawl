// The snowboard cross knockout: the plan for every field size, the seeding for every team split, and who goes
// through and who stands on the podium when riders finish, fall short, do not start or dead-heat.
import { describe, expect, it } from 'vitest';
import { rng } from '../../rng';
import type { Team } from '../engines/teams';
import {
  advancers, crossHeatPairs, drawLots, fastestLosers, nextPairs, placed, placings, planFor, podium, rankHeat, seedPairs, seedRoundOne, wholeRound,
} from './bracket';
import type { BracketEvent, HeatLine, Lots, Ride } from './bracket';

/** `top`: how many of each heat of round one go through by place. `fl`: its fastest-loser places. */
const TABLE: Record<number, { r1: number[] | null; top: number; fl: number; semi: boolean; races: number }> = {
  2: { r1: null, top: 1, fl: 0, semi: false, races: 1 },
  3: { r1: null, top: 1, fl: 0, semi: false, races: 1 },
  4: { r1: [2, 2], top: 1, fl: 0, semi: false, races: 3 },
  5: { r1: [3, 2], top: 1, fl: 0, semi: false, races: 3 },
  6: { r1: [3, 3], top: 2, fl: 0, semi: true, races: 5 },
  7: { r1: [4, 3], top: 2, fl: 0, semi: true, races: 5 },
  8: { r1: [4, 4], top: 2, fl: 0, semi: true, races: 5 },
  9: { r1: [3, 3, 3], top: 1, fl: 1, semi: true, races: 6 },
  10: { r1: [4, 3, 3], top: 1, fl: 1, semi: true, races: 6 },
  11: { r1: [4, 4, 3], top: 1, fl: 1, semi: true, races: 6 },
  12: { r1: [4, 4, 4], top: 1, fl: 1, semi: true, races: 6 },
  13: { r1: [4, 3, 3, 3], top: 1, fl: 0, semi: true, races: 7 },
  14: { r1: [4, 4, 3, 3], top: 1, fl: 0, semi: true, races: 7 },
  15: { r1: [4, 4, 4, 3], top: 1, fl: 0, semi: true, races: 7 },
  16: { r1: [4, 4, 4, 4], top: 1, fl: 0, semi: true, races: 7 },
};

const ids = (n: number, p = 'p') => Array.from({ length: n }, (_, i) => `${p}${i + 1}`);
const teamsOf = (a: number, b: number): Team[] => {
  const A = ids(a, 'a'), B = ids(b, 'b');
  return [{ teamId: 'A', captainId: A[0], memberIds: A }, { teamId: 'B', captainId: B[0], memberIds: B }];
};
const done = (id: string, ms: number): Ride => ({ id, ms, m: 500 });
const short = (id: string, m: number): Ride => ({ id, m });
const dns = (id: string): Ride => ({ id, m: 0, dns: true });
const order = (lines: HeatLine[]) => lines.map((l) => l.id);

describe('planFor', () => {
  it('every field from 2 to 16 matches the table, races included', () => {
    for (let n = 2; n <= 16; n++) {
      const t = TABLE[n], p = planFor(n);
      const want = t.r1 == null ? [{ name: 'final', heats: [n], through: 1, fastestLosers: 0 }]
        : [{ name: 'round1', heats: t.r1, through: t.top, fastestLosers: t.fl },
          ...(t.semi ? [{ name: 'semi', heats: [2, 2], through: 1, fastestLosers: 0 }] : []),
          { name: 'final', heats: [2], through: 1, fastestLosers: 0 }];
      expect(p.rounds, `n=${n}`).toEqual(want);
      expect(p.races, `n=${n}`).toBe(t.races);
      expect(p.rounds[0].heats.reduce((s, x) => s + x, 0)).toBe(n);
    }
  });
  it('the semis start from four and the final from two: the places of each heat to go through, plus fastest losers', () => {
    for (let n = 6; n <= 16; n++) { const r = planFor(n).rounds[0]; expect(r.heats.length * r.through + r.fastestLosers, `n=${n}`).toBe(4); }
    for (const n of [4, 5]) { const r = planFor(n).rounds[0]; expect(r.heats.length * r.through + r.fastestLosers).toBe(2); }
  });
  it('only a field of four or five rides round one in pairs; from six up no heat of round one is a pair', () => {
    for (let n = 6; n <= 16; n++) expect(Math.min(...planFor(n).rounds[0].heats), `n=${n}`).toBeGreaterThanOrEqual(3);
    for (let n = 6; n <= 8; n++) expect(planFor(n).races).toBe(5);
    // every heat that sends two on has a third rider to beat
    for (let n = 4; n <= 16; n++) { const r = planFor(n).rounds[0]; expect(Math.min(...r.heats), `n=${n}`).toBeGreaterThan(r.through); }
  });
  it('a round that lost its zeros and empty lists on the way is whole again, and keeps how many go through', () => {
    for (let n = 2; n <= 16; n++) for (const r of planFor(n).rounds) expect(wholeRound(JSON.parse(JSON.stringify(r, (_k, v) => (v === 0 ? undefined : v)))), `n=${n}`).toEqual(r);
    expect(wholeRound({ name: 'round1', heats: { 0: 4, 1: 3 } as unknown as number[], through: 2 })).toEqual({ name: 'round1', heats: [4, 3], through: 2, fastestLosers: 0 });
    expect(wholeRound({ name: 'final' })).toEqual({ name: 'final', heats: [], through: 1, fastestLosers: 0 });
  });
  it('a field outside 2..16 throws a RangeError', () => {
    for (const n of [-1, 0, 1, 17, 40, 2.5, NaN]) expect(() => planFor(n), `n=${n}`).toThrow(RangeError);
  });
});

describe('seedRoundOne', () => {
  it('every field and team split over 50 seeds: plan sizes, both teams in every heat, captains apart, all placed once', () => {
    for (let n = 2; n <= 16; n++) {
      const plan = planFor(n);
      for (const a of [Math.floor(n / 2), Math.ceil(n / 2)]) {
        const teams = teamsOf(a, n - a);
        for (let seed = 0; seed < 50; seed++) {
          const heats = seedRoundOne(teams, plan, rng(seed));
          const tag = `n=${n} a=${a} seed=${seed}`;
          expect(heats.map((h) => h.length), tag).toEqual(plan.rounds[0].heats);
          expect(heats.flat().sort(), tag).toEqual([...teams[0].memberIds, ...teams[1].memberIds].sort());
          for (const h of heats) {
            expect(h.some((id) => id.startsWith('a')), tag).toBe(true);
            expect(h.some((id) => id.startsWith('b')), tag).toBe(true);
          }
          if (heats.length > 1) {
            const at = (id: string) => heats.findIndex((h) => h.includes(id));
            expect(at('a1'), tag).not.toBe(at('b1'));
          }
        }
      }
    }
  });
  it('the shuffle depends on the seed, and the same seed deals the same heats', () => {
    const teams = teamsOf(6, 6), plan = planFor(12);
    expect(seedRoundOne(teams, plan, rng(7))).toEqual(seedRoundOne(teams, plan, rng(7)));
    const deals = new Set(Array.from({ length: 20 }, (_, s) => JSON.stringify(seedRoundOne(teams, plan, rng(s)))));
    expect(deals.size).toBeGreaterThan(1);
  });
  it('teams that do not fit the plan throw', () => {
    expect(() => seedRoundOne(teamsOf(3, 3), planFor(8), rng(1))).toThrow();
  });
});

describe('drawLots', () => {
  it('a distinct lot from 1 for everyone, the same for the same seed', () => {
    const list = ids(9), l = drawLots(list, rng(3));
    expect(Object.keys(l).sort()).toEqual([...list].sort());
    expect(Object.values(l).sort((x, y) => x - y)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(drawLots(list, rng(3))).toEqual(l);
  });
});

describe('rankHeat', () => {
  it('finishers by time, then the rest by metres, then did-not-start, places 1.. unshared', () => {
    const lines = rankHeat([dns('d'), short('s1', 300), done('f2', 41000), short('s2', 420), done('f1', 40000)], {});
    expect(order(lines)).toEqual(['f1', 'f2', 's2', 's1', 'd']);
    expect(lines.map((l) => l.place)).toEqual([1, 2, 3, 4, 5]);
    expect(lines[0].ms).toBe(40000);
    expect(lines[2].ms).toBeUndefined();
    expect(lines[4].dns).toBe(true);
  });
  it('a dead level goes to the lower lot, at every level', () => {
    const lots = { x: 2, y: 1, u: 4, v: 3, d1: 6, d2: 5 };
    expect(order(rankHeat([done('x', 40000), done('y', 40000)], lots))).toEqual(['y', 'x']);
    expect(order(rankHeat([short('u', 300), short('v', 300)], lots))).toEqual(['v', 'u']);
    expect(order(rankHeat([dns('d1'), dns('d2')], lots))).toEqual(['d2', 'd1']);
  });
  it('a time on a did-not-start rider is ignored', () => {
    const lines = rankHeat([{ id: 'z', ms: 1, m: 0, dns: true }, short('s', 10)], {});
    expect(order(lines)).toEqual(['s', 'z']);
    expect(lines[1].ms).toBeUndefined();
  });
  it('a walkover: the one rider who started wins, with no time', () => {
    const lines = rankHeat([dns('d'), short('w', 0)], {});
    expect(lines[0]).toEqual({ id: 'w', place: 1, m: 0 });
  });
});

describe('fastestLosers and advancers', () => {
  it('by time across heats of different sizes, never a heat winner', () => {
    const heats = [
      rankHeat([done('a', 40000), done('b', 43000), done('c', 44000), done('d', 45000)], {}),
      rankHeat([done('e', 41000), done('f', 42500), done('g', 46000)], {}),
      rankHeat([done('h', 39000), done('i', 42000), short('j', 400)], {}),
    ];
    expect(fastestLosers(heats, 1, {})).toEqual(['i']);
    expect(fastestLosers(heats, 3, {})).toEqual(['i', 'f', 'b']);
    expect(advancers(planFor(10).rounds[0], heats, {})).toEqual({ ids: ['a', 'e', 'h', 'i'], lucky: ['i'] });
  });
  it('non-finishers by metres after every finisher, dns last, ties by lots; fewer when the round is short', () => {
    const heats = [
      rankHeat([done('w1', 40000), short('s300', 300), dns('d1')], {}),
      rankHeat([done('w2', 40000), short('s450', 450), short('t450', 450)], {}),
      rankHeat([done('w3', 40000), done('late', 60000)], {}),
    ];
    const lots = { t450: 1, s450: 2 };
    expect(fastestLosers(heats, 5, lots)).toEqual(['late', 't450', 's450', 's300', 'd1']);
    expect(fastestLosers(heats, 9, lots)).toHaveLength(5);
    expect(fastestLosers(heats, 0, lots)).toEqual([]);
  });
  it('a dns rider goes through only when nobody who started is left', () => {
    const heats = [rankHeat([done('w1', 40000), dns('d1')], {}), rankHeat([done('w2', 40000), dns('d2')], {}),
      rankHeat([done('w3', 40000), short('s', 10)], {})];
    expect(fastestLosers(heats, 1, {})).toEqual(['s']);
    expect(fastestLosers(heats, 2, { d1: 2, d2: 1 })).toEqual(['s', 'd2']);
  });
  it('a heat where nobody started has no winner: its place goes to one more fastest loser', () => {
    const lots = { x: 1, y: 2 };
    const heats = [
      rankHeat([done('a', 40000), done('b', 42000)], {}),
      rankHeat([dns('x'), dns('y')], lots),
      rankHeat([done('c', 41000), done('d', 43000)], {}),
    ];
    const pairs = { name: 'round1' as const, heats: [2, 2, 2], through: 1, fastestLosers: 1 };
    expect(advancers(pairs, heats, lots)).toEqual({ ids: ['a', 'c', 'b', 'd'], lucky: ['b', 'd'] });
  });
  it('top two: the first two of each heat, winners first, and nobody else however fast', () => {
    const heats = [
      rankHeat([done('a', 40000), done('b', 40100), done('c', 40200), done('d', 40300)], {}),
      rankHeat([done('e', 50000), done('f', 51000), done('g', 52000)], {}),
    ];
    const r = planFor(7).rounds[0];
    expect(advancers(r, heats, {})).toEqual({ ids: ['a', 'e', 'b', 'f'], lucky: [] });   // (c beat everyone in the other heat, and is out)
    expect(heats.map((h) => h.map((l) => placed(r, l)))).toEqual([[true, true, false, false], [true, true, false]]);
    // while only the first heat is in: its two, and no place held
    expect(advancers(r, heats.slice(0, 1), {})).toEqual({ ids: ['a', 'b'], lucky: [] });
    // a runner-up who did not finish is through all the same: second is second
    const far = [rankHeat([done('a', 40000), short('b', 300), short('c', 200)], {}), heats[1]];
    expect(advancers(planFor(6).rounds[0], far, {}).ids).toEqual(['a', 'e', 'b', 'f']);
  });
  it('top two with a rider who did not start: they never take a place, in second or anywhere', () => {
    const r = planFor(6).rounds[0];
    // two of three started: both are through, the absent third is out
    const heats = [rankHeat([done('a', 40000), dns('x'), done('b', 41000)], {}), rankHeat([done('c', 42000), done('d', 43000), done('e', 44000)], {})];
    expect(advancers(r, heats, {})).toEqual({ ids: ['a', 'c', 'b', 'd'], lucky: [] });
    expect(placed(r, heats[0][2])).toBe(false);
  });
  it('top two, a heat with fewer starters than places: the spare place goes to the fastest of the rest', () => {
    const r = planFor(6).rounds[0], lots = { x: 1, y: 2 };
    // a walkover in the first heat: one spare place, taken by the third of the other heat (a starter before any absentee)
    const walk = [rankHeat([short('a', 0), dns('x'), dns('y')], lots), rankHeat([done('c', 42000), done('d', 43000), done('e', 44000)], lots)];
    expect(advancers(r, walk, lots)).toEqual({ ids: ['a', 'c', 'd', 'e'], lucky: ['e'] });
    // nobody started the first heat: two spare places, and only one starter left to take one
    const none = [rankHeat([dns('a'), dns('x'), dns('y')], lots), walk[1]];
    expect(advancers(r, none, lots)).toEqual({ ids: ['c', 'd', 'e', 'x'], lucky: ['e', 'x'] });
    // while the round is being ridden the spare place is held by whoever is best of the rest so far
    expect(advancers(r, walk.slice(0, 1), lots)).toEqual({ ids: ['a', 'x'], lucky: ['x'] });
  });
  it('for 4 or 5 entrants the two heat winners ride the final', () => {
    const heats = [rankHeat([done('a', 40000), done('b', 39000), done('c', 41000)], {}), rankHeat([done('d', 45000), done('e', 46000)], {})];
    expect(advancers(planFor(5).rounds[0], heats, {})).toEqual({ ids: ['b', 'd'], lucky: [] });
  });
});

describe('seedPairs', () => {
  const team = (id: string) => (id.startsWith('a') ? 'A' : 'B') as 'A' | 'B';
  const never = () => false;
  const q = (list: string[]) => list.map((id, i) => ({ id, ms: 40000 + i * 1000, m: 500 }));
  it('two qualifiers: the one pair, faster first', () => {
    expect(seedPairs([{ id: 'b1', ms: 41000, m: 500 }, { id: 'a1', ms: 40000, m: 500 }], team, never)).toEqual([['a1', 'b1']]);
  });
  it('2+2: cross-team pairs first, 1v4 2v3 when both cross pairings are open', () => {
    // 1v4 2v3 would be a1-a2, b1-b2 (no cross pairs): 1v3 2v4 comes before 1v2 3v4
    expect(seedPairs(q(['a1', 'b1', 'b2', 'a2']), team, never)).toEqual([['a1', 'b2'], ['b1', 'a2']]);
    // 1v4 2v3 when it is cross-team
    expect(seedPairs(q(['a1', 'a2', 'b1', 'b2']), team, never)).toEqual([['a1', 'b2'], ['a2', 'b1']]);
    expect(seedPairs(q(['a1', 'b1', 'a2', 'b2']), team, never)).toEqual([['a1', 'b2'], ['b1', 'a2']]);
  });
  it('2+2 with a rematch: the other cross-team pairing', () => {
    const met = (x: string, y: string) => [x, y].sort().join() === 'a1,b2';
    expect(seedPairs(q(['a1', 'b1', 'a2', 'b2']), team, met)).toEqual([['a1', 'b1'], ['a2', 'b2']]);
  });
  it('2+2 with rematches in both cross pairings: still cross-team, the fewer rematches', () => {
    const met = (x: string, y: string) => ['a1,b2', 'a2,b2', 'a1,b1'].includes([x, y].sort().join());
    // 1v4 2v3 = a1-b2 (met), b1-a2: one rematch; 1v2 3v4 = a1-b1, a2-b2: two; 1v3 2v4 is not cross-team
    expect(seedPairs(q(['a1', 'b1', 'a2', 'b2']), team, met)).toEqual([['a1', 'b2'], ['b1', 'a2']]);
    const all = () => true;
    expect(seedPairs(q(['a1', 'b1', 'a2', 'b2']), team, all)).toEqual([['a1', 'b2'], ['b1', 'a2']]);
  });
  it('3+1: one cross pair whatever the pairing, so rematches and then seeding decide', () => {
    expect(seedPairs(q(['a1', 'a2', 'a3', 'b1']), team, never)).toEqual([['a1', 'b1'], ['a2', 'a3']]);
    const met = (x: string, y: string) => [x, y].sort().join() === 'a1,b1';
    expect(seedPairs(q(['a1', 'a2', 'a3', 'b1']), team, met)).toEqual([['a1', 'a3'], ['a2', 'b1']]);
  });
  it('4+0: no cross pairs, rematches then 1v4 2v3', () => {
    expect(seedPairs(q(['a1', 'a2', 'a3', 'a4']), team, never)).toEqual([['a1', 'a4'], ['a2', 'a3']]);
    const met = (x: string, y: string) => [x, y].sort().join() === 'a1,a4';
    expect(seedPairs(q(['a1', 'a2', 'a3', 'a4']), team, met)).toEqual([['a1', 'a3'], ['a2', 'a4']]);
  });
  it('qualifying order: time, then a winner without a time, then metres, then lots', () => {
    const quals = [{ id: 'a4', m: 300 }, { id: 'a3', m: 500 }, { id: 'a2', ms: 42000, m: 500 }, { id: 'a1', ms: 40000, m: 500 }];
    expect(seedPairs(quals, team, never)).toEqual([['a1', 'a4'], ['a2', 'a3']]);
    const level = [{ id: 'a1', m: 300 }, { id: 'a2', m: 300 }, { id: 'a3', m: 300 }, { id: 'a4', m: 300 }];
    expect(seedPairs(level, team, never, { a4: 1, a3: 2, a2: 3, a1: 4 })).toEqual([['a4', 'a1'], ['a3', 'a2']]);
  });
  it('any other count throws', () => {
    expect(() => seedPairs(q(['a1', 'a2', 'a3']), team, never)).toThrow();
  });
  describe('the top two of two heats', () => {
    // heat X: x1 beat x2; heat Y: y1 beat y2. Every way the four can be split between the teams, and every order
    // their four times can come in.
    const FOUR = ['x1', 'x2', 'y1', 'y2'];
    const ORDERS = [['x1', 'x2', 'y1', 'y2'], ['x1', 'y1', 'x2', 'y2'], ['x1', 'y1', 'y2', 'x2'], ['y1', 'x1', 'y2', 'x2'], ['y1', 'y2', 'x1', 'x2'], ['y1', 'x1', 'x2', 'y2']];
    const round1 = planFor(8).rounds[0];
    /** The two heats' lines, with each rider's time from where they come in `order`. */
    const heatsOf = (order: string[]): HeatLine[][] => [['x1', 'x2'], ['y1', 'y2']].map((h) => h.map((id, k) => ({ id, place: k + 1, ms: 40000 + order.indexOf(id) * 1000, m: 900 })));
    const sorted = (ps: [string, string][]) => ps.map((p) => [...p].sort().join('-')).sort();
    const NATURAL = ['x1-y2', 'x2-y1'];
    it("each winner meets the other heat's runner-up, whatever the teams and the times: the two winners meet only in the final", () => {
      for (let bits = 0; bits < 16; bits++) {
        const teamA = FOUR.filter((_, i) => bits & (1 << i)), team = (id: string) => (teamA.includes(id) ? 'A' : 'B');
        for (const o of ORDERS) {
          const lines = heatsOf(o), through = advancers(round1, lines, {}).ids;
          expect(sorted(nextPairs(round1, lines, through, team, (p, q) => p[0] === q[0])), `A=${teamA.join()} order=${o.join()}`).toEqual(NATURAL);
        }
      }
    });
    it('when both those pairs are team-mates the draw stands, and the final is one team against the other', () => {
      // x1 and y2 are A, y1 and x2 are B: drawn by teams alone, the two winners would have met
      const team = (id: string) => (['x1', 'y2'].includes(id) ? 'A' : 'B'), lines = heatsOf(ORDERS[0]);
      expect(sorted(seedPairs(advancers(round1, lines, {}).ids.map((id) => lines.flat().find((l) => l.id === id)!), team, (p, q) => p[0] === q[0]))).toEqual(['x1-y1', 'x2-y2']);
      const semis = nextPairs(round1, lines, advancers(round1, lines, {}).ids, team, (p, q) => p[0] === q[0]);
      expect(sorted(semis)).toEqual(NATURAL);
      for (const [p, q] of semis) expect(team(p)).toBe(team(q));
    });
    it("the faster of each pair is named first, the first heat's winner's pair first", () => {
      expect(crossHeatPairs(round1, heatsOf(ORDERS[2]))).toEqual([['x1', 'y2'], ['y1', 'x2']]);
      expect(crossHeatPairs(round1, heatsOf(['y2', 'y1', 'x2', 'x1']))).toEqual([['y2', 'x1'], ['y1', 'x2']]);
    });
    it('not that shape: a heat whose runner-up did not start, one heat each way, or a round that sends one a heat', () => {
      const lines = heatsOf(ORDERS[0]);
      expect(crossHeatPairs(round1, [lines[0], [lines[1][0], { ...lines[1][1], dns: true as const }]])).toBeNull();
      expect(crossHeatPairs(round1, [lines[0]])).toBeNull();
      expect(crossHeatPairs(planFor(12).rounds[0], [...lines, lines[0]])).toBeNull();
    });
  });
});

/** Ride a whole event from round one's riders, each round by `ride` (id to ride), as the game would (everyone of
 *  one team, so the pairs are drawn by rematches and qualifying order alone). */
function runEvent(n: number, r1: string[][], ride: (id: string, round: string) => Ride, lots: Lots): BracketEvent {
  const plan = planFor(n), rounds: BracketEvent['rounds'] = [];
  let heats = r1;
  plan.rounds.forEach((pr, k) => {
    const lines = heats.map((h) => rankHeat(h.map((id) => ride(id, pr.name)), lots));
    rounds.push({ name: pr.name, heats: lines });
    if (k === plan.rounds.length - 1) return;
    const { ids: through } = advancers(pr, lines, lots);
    const qual = through.map((id) => lines.flat().find((l) => l.id === id)!);
    const met = (a: string, b: string) => rounds.some((r) => r.heats.some((h) => h.some((l) => l.id === a) && h.some((l) => l.id === b)));
    heats = seedPairs(qual, () => 'A', met, lots).map((p) => [...p]);
  });
  return { rounds };
}
const speed = (table: Record<string, number>) => (id: string): Ride => done(id, table[id]);
const ranks = (e: BracketEvent, lots: Lots) => placings(e, lots).map((p) => p.playerId);

describe('podium and placings', () => {
  it('8 entrants: two heats of four, the top two of each in the semi-finals across the heats, bronze to the faster losing semi-finalist', () => {
    const t: Record<string, number> = Object.fromEntries(ids(8).map((id, i) => [id, 40000 + i * 1000]));
    const e = runEvent(8, [['p1', 'p4', 'p5', 'p8'], ['p2', 'p3', 'p6', 'p7']], speed(t), {});
    expect(e.rounds.map((r) => r.heats.length)).toEqual([2, 2, 1]);
    expect(e.rounds[1].heats.map(order)).toEqual([['p1', 'p3'], ['p2', 'p4']]);
    expect(order(e.rounds[2].heats[0])).toEqual(['p1', 'p2']);
    expect(podium(e, {})).toEqual(['p1', 'p2', 'p3']);
    expect(ranks(e, {})).toEqual(['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8']);
    expect(placings(e, {}).map((p) => p.rank)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });
  it('7 entrants: a heat of four and a heat of three; third in the four is out though faster than the second of the other heat', () => {
    const t = { p1: 40000, p4: 40500, p5: 41000, p7: 47000, p2: 42000, p3: 43000, p6: 46000 };
    const e = runEvent(7, [['p1', 'p4', 'p5', 'p7'], ['p2', 'p3', 'p6']], speed(t), {});
    expect(e.rounds.map((r) => r.heats.length)).toEqual([2, 2, 1]);
    expect(e.rounds[1].heats.flat().map((l) => l.id).sort()).toEqual(['p1', 'p2', 'p3', 'p4']);
    expect(e.rounds[1].heats.map(order)).toEqual([['p1', 'p3'], ['p4', 'p2']]);
    expect(podium(e, {})).toEqual(['p1', 'p4', 'p2']);
    // the other beaten semi-finalist, then round one's losers by their rides
    expect(ranks(e, {})).toEqual(['p1', 'p4', 'p2', 'p3', 'p5', 'p6', 'p7']);
  });
  it('6 entrants: two heats of three, and a runner-up of round one goes on to win', () => {
    // p4 is second to p1 in round one, then rides faster in the semi-final and the final
    const ride = (id: string, round: string) => done(id, id === 'p4' && round !== 'round1' ? 30000
      : ({ p1: 40000, p2: 41000, p3: 42000, p4: 43000, p5: 44000, p6: 45000 } as Record<string, number>)[id]);
    const e = runEvent(6, [['p1', 'p4', 'p5'], ['p2', 'p3', 'p6']], ride, {});
    expect(advancers(planFor(6).rounds[0], e.rounds[0].heats, {})).toEqual({ ids: ['p1', 'p2', 'p4', 'p3'], lucky: [] });
    expect(e.rounds[1].heats.map(order)).toEqual([['p1', 'p3'], ['p4', 'p2']]);
    expect(podium(e, {})).toEqual(['p4', 'p1', 'p2']);
    expect(ranks(e, {})).toEqual(['p4', 'p1', 'p2', 'p3', 'p5', 'p6']);
    expect(placings(e, {}).map((p) => p.rank)).toEqual([1, 2, 3, 4, 5, 6]);
  });
  it('4 entrants: bronze is the fastest round-one loser', () => {
    const t = { p1: 40000, p2: 44000, p3: 41000, p4: 43000 };
    const e = runEvent(4, [['p1', 'p2'], ['p3', 'p4']], speed(t), {});
    expect(e.rounds.map((r) => r.name)).toEqual(['round1', 'final']);
    expect(podium(e, {})).toEqual(['p1', 'p3', 'p4']);
    expect(ranks(e, {})).toEqual(['p1', 'p3', 'p4', 'p2']);
  });
  it('5 entrants: bronze from round one, across the heat of three and the pair', () => {
    const t = { p1: 40000, p2: 46000, p3: 44000, p4: 41000, p5: 42000 };
    const e = runEvent(5, [['p1', 'p2', 'p3'], ['p4', 'p5']], speed(t), {});
    expect(podium(e, {})).toEqual(['p1', 'p4', 'p5']);
    expect(ranks(e, {})).toEqual(['p1', 'p4', 'p5', 'p3', 'p2']);
  });
  it('3 entrants: one final of three, its order is the podium', () => {
    const e = runEvent(3, [['p1', 'p2', 'p3']], (id) => (id === 'p2' ? short(id, 200) : done(id, id === 'p1' ? 41000 : 40000)), {});
    expect(e.rounds).toHaveLength(1);
    expect(podium(e, {})).toEqual(['p3', 'p1', 'p2']);
    expect(placings(e, {})).toEqual([{ playerId: 'p3', rank: 1 }, { playerId: 'p1', rank: 2 }, { playerId: 'p2', rank: 3 }]);
  });
  it('2 entrants: gold and silver only', () => {
    const e = runEvent(2, [['p1', 'p2']], speed({ p1: 41000, p2: 40000 }), {});
    expect(podium(e, {})).toEqual(['p2', 'p1']);
    expect(ranks(e, {})).toEqual(['p2', 'p1']);
  });
  it('a walkover in a semi: the rider who did not start ranks behind the timed semi loser', () => {
    const t: Record<string, number> = Object.fromEntries(ids(8).map((id, i) => [id, 40000 + i * 1000]));
    const ride = (id: string, round: string) => (round === 'semi' && id === 'p1' ? dns(id) : round === 'semi' && id === 'p3' ? short(id, 0) : done(id, t[id]));
    const e = runEvent(8, [['p1', 'p4', 'p5', 'p8'], ['p2', 'p3', 'p6', 'p7']], ride, {});
    const semis = e.rounds[1].heats;
    const walk = semis.find((h) => h.some((l) => l.id === 'p1'))!;
    expect(walk[0]).toEqual({ id: 'p3', place: 1, m: 0 });
    expect(order(e.rounds[2].heats[0])).toEqual(['p2', 'p3']);
    expect(seedPairs([walk[0], e.rounds[1].heats.find((h) => h !== walk)![0]], () => 'A', () => false)).toEqual([['p2', 'p3']]);   // untimed seeds after timed
    expect(podium(e, {})).toEqual(['p2', 'p3', 'p4']);
    expect(ranks(e, {})).toEqual(['p2', 'p3', 'p4', 'p1', 'p5', 'p6', 'p7', 'p8']);
  });
  it('a dead level decided by lots: in the final and for bronze', () => {
    const lots = { p3: 1, p2: 2, p1: 3, p4: 4 };
    const e = runEvent(4, [['p1', 'p2'], ['p3', 'p4']], (id) => done(id, id === 'p1' || id === 'p3' ? 40000 : 44000), lots);
    expect(podium(e, lots)).toEqual(['p3', 'p1', 'p2']);
    expect(ranks(e, lots)).toEqual(['p3', 'p1', 'p2', 'p4']);
  });
  it('before the final is ridden there is no podium', () => {
    expect(podium({ rounds: [] }, {})).toEqual([]);
  });
});

describe('determinism', () => {
  it('the same teams, seed and rides give the same heats, lots, pairs and placings', () => {
    const go = (seed: number) => {
      const r = rng(seed), teams = teamsOf(6, 5), plan = planFor(11);
      const lots = drawLots([...teams[0].memberIds, ...teams[1].memberIds], r);
      const heats = seedRoundOne(teams, plan, r);
      const t = (id: string) => 40000 + (id.charCodeAt(1) * 977 + Number(id.slice(1)) * 131) % 5000;
      const e = runEvent(11, heats, (id) => ({ id, ms: Math.floor(t(id) / 2000) * 2000, m: 500 }), lots);
      return { lots, heats, e, p: placings(e, lots) };
    };
    expect(go(42)).toEqual(go(42));
    expect(go(42).p.map((x) => x.rank)).toEqual(Array.from({ length: 11 }, (_, i) => i + 1));
  });
  it('a top-two field too: 6, 7 and 8 riders, with times that tie', () => {
    for (const n of [6, 7, 8]) {
      const go = (seed: number) => {
        const r = rng(seed), teams = teamsOf(Math.ceil(n / 2), Math.floor(n / 2)), plan = planFor(n);
        const lots = drawLots([...teams[0].memberIds, ...teams[1].memberIds], r);
        const heats = seedRoundOne(teams, plan, r);
        const e = runEvent(n, heats, (id) => ({ id, ms: 40000 + (Number(id.slice(1)) % 2) * 2000, m: 500 }), lots);
        return { lots, heats, e, p: placings(e, lots) };
      };
      expect(go(9)).toEqual(go(9));
      expect(go(9).e.rounds.map((x) => x.heats.length), `n=${n}`).toEqual([2, 2, 1]);
      expect(go(9).p.map((x) => x.rank)).toEqual(Array.from({ length: n }, (_, i) => i + 1));
      expect(new Set(go(9).p.map((x) => x.playerId)).size).toBe(n);
    }
  });
});
