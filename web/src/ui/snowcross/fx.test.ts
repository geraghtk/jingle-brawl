// The picture's numbers for North Pole Snowboard Cross: which riders share a panel and where the panels are, when
// a camera holds its pack, the places on the plates, the bibs of a heat, and the grid of a team before the start.
import { describe, expect, it } from 'vitest';
import { SIDE_COLORS } from '../teamColors';
import { AIM_IN, aimShift, BIBS, bibLanes, bibOf, chaseRoom, drawnPacks, drawnPanes, FIT_IN, FIT_MOST, fitBack, PACK_REACH, panesKey, EDGE_IN, EDGE_OUT, heirOf, holdsAll, JOIN_AT, LANE_PITCH, leadsAlone, LEVEL_M, lineupGrid, packsFor, packsKey, panelsFor, platePlaces, rearOf, ROOM_MAX, SPLIT_AT, splitFor, spreadOf } from './fx';

describe('the spread, and the split it calls for', () => {
  it('the spread is from the first rider to the last, whatever their lanes', () => {
    expect(spreadOf([100, 130])).toBe(30);
    expect(spreadOf([130, 100])).toBe(30);
    expect(spreadOf([210, 180, 240, 199])).toBe(60);
    expect(spreadOf([50, 50, 50])).toBe(0);
    expect(spreadOf([])).toBe(0);
  });
  it('splits past 30 m and joins again only under 20 m', () => {
    expect([SPLIT_AT, JOIN_AT]).toEqual([30, 20]);
    expect(splitFor(30, false)).toBe(false);
    expect(splitFor(30.1, false)).toBe(true);
    expect(splitFor(25, true)).toBe(true);          // between the two: stays as it was
    expect(splitFor(25, false)).toBe(false);
    expect(splitFor(20, true)).toBe(false);
    expect(splitFor(20.1, true)).toBe(true);
  });
  it('three riders bunched and one dropped: the bunch keeps one panel, the dropped rider has the other, then they join', () => {
    let packs: number[][] | null = null;
    const steps = [[100, 101, 102, 99], [140, 141, 139, 112], [200, 201, 199, 168], [260, 259, 261, 236], [300, 301, 299, 282]];
    const seen = steps.map((s) => (packs = packsFor(s, packs)));
    expect(seen).toEqual([[[0, 1, 2, 3]], [[0, 1, 2, 3]], [[0, 1, 2], [3]], [[0, 1, 2], [3]], [[0, 1, 2, 3]]]);
  });
  it('for two riders the spread is exactly the gap the duel has always used', () => {
    let a = false, b = false;
    for (let t = 0; t < 400; t++) {
      const s0 = 100 + t * 1.3 + Math.sin(t / 9) * 40, s1 = 100 + t * 1.3 + Math.cos(t / 14) * 25;
      a = splitFor(s0 - s1, a);                    // the duel's own sum
      b = splitFor(spreadOf([s0, s1]), b);
      expect(b).toBe(a);
    }
  });
});

describe('packsFor: the picture splits by pack, not by rider', () => {
  const ALL4 = [[0, 1, 2, 3]];
  it('everyone together is one pack, for two, three and four riders', () => {
    expect(packsFor([100, 104], null)).toEqual([[0, 1]]);
    expect(packsFor([100, 112, 95], null)).toEqual([[0, 1, 2]]);
    expect(packsFor([100, 112, 95, 120], null)).toEqual(ALL4);
    expect(packsFor([], null)).toEqual([]);
    expect(packsFor([55], null)).toEqual([[0]]);
  });
  it('four riders: the leaders together and the chasers together (two panels, not four)', () => {
    expect(packsFor([300, 250, 296, 255], null)).toEqual([[0, 2], [1, 3]]);
  });
  it('one rider away: off the front, or off the back', () => {
    expect(packsFor([240, 200, 205, 198], null)).toEqual([[0], [1, 2, 3]]);
    expect(packsFor([200, 205, 150, 198], null)).toEqual([[0, 1, 3], [2]]);
    expect(packsFor([240, 200, 205], null)).toEqual([[0], [1, 2]]);
    expect(packsFor([150, 200, 205], null)).toEqual([[1, 2], [0]]);
  });
  it('three packs, and four only when every rider is strung out', () => {
    expect(packsFor([300, 200, 296, 100], null)).toEqual([[0, 2], [1], [3]]);
    expect(packsFor([100, 200, 300], null)).toEqual([[2], [1], [0]]);
    expect(packsFor([100, 400, 200, 300], null)).toEqual([[1], [3], [2], [0]]);
  });
  it('the front pack is first whatever its lanes, and a pack lists its riders in lane order', () => {
    expect(packsFor([100, 101, 300, 299], null)).toEqual([[2, 3], [0, 1]]);
    expect(packsFor([299, 100, 300, 101], null)).toEqual([[0, 2], [1, 3]]);
    // (the rider in front inside a pack does not reorder it)
    expect(packsFor([290, 100, 300, 295], null)).toEqual([[0, 2, 3], [1]]);
    expect(packsFor([300, 100, 290, 295], null)).toEqual([[0, 2, 3], [1]]);
  });
  it('a pair inside a larger field breaks past 30 m and joins again only under 20 m', () => {
    // lanes 1 and 2 (indexes 0 and 1) lead; lanes 3 and 4 are a pack a long way back throughout
    const lead = (gap: number, prev: number[][] | null) => packsFor([500, 500 - gap, 300, 296], prev);
    const together = [[0, 1], [2, 3]], apart = [[0], [1], [2, 3]];
    expect(lead(30, together)).toEqual(together);
    expect(lead(30.1, together)).toEqual(apart);
    expect(lead(25, together)).toEqual(together);              // between the two: stays as it was
    expect(lead(25, apart)).toEqual(apart);
    expect(lead(20.1, apart)).toEqual(apart);
    expect(lead(20, apart)).toEqual(together);
    // the other way round (the lane behind leads): the same
    const swap = (gap: number, prev: number[][] | null) => packsFor([500 - gap, 500, 300, 296], prev);
    expect(swap(30.1, together)).toEqual([[1], [0], [2, 3]]);
    expect(swap(25, [[1], [0], [2, 3]])).toEqual([[1], [0], [2, 3]]);
    expect(swap(19.9, [[1], [0], [2, 3]])).toEqual(together);
    // and at the back of a field of three
    expect(packsFor([500, 300, 269.9], [[0], [1, 2]])).toEqual([[0], [1], [2]]);
    expect(packsFor([500, 300, 275], [[0], [1], [2]])).toEqual([[0], [1], [2]]);
    expect(packsFor([500, 300, 275], [[0], [1, 2]])).toEqual([[0], [1, 2]]);
  });
  it('a field of three or four keeps a pack a little longer: apart past 40 m, together again under 28 m', () => {
    expect(PACK_REACH).toEqual({ split: 40, join: 28 });
    expect(PACK_REACH.split).toBeGreaterThan(SPLIT_AT); expect(PACK_REACH.join).toBeGreaterThan(JOIN_AT);
    const pair = (gap: number, prev: number[][] | null) => packsFor([500, 500 - gap, 300, 296], prev, undefined, PACK_REACH);
    const together = [[0, 1], [2, 3]], apart = [[0], [1], [2, 3]];
    expect(pair(35, together)).toEqual(together);              // (two riders alone would have split at 30)
    expect(packsFor([500, 465, 300, 296], together)).toEqual(apart);
    expect(pair(40, together)).toEqual(together);
    expect(pair(40.1, together)).toEqual(apart);
    expect(pair(30, apart)).toEqual(apart);
    expect(pair(28, apart)).toEqual(together);
    // the heat in the photographs: riders 31 m and 37 m apart in two pairs are two panels, not four
    expect(packsFor([531, 500, 437, 400], [[0, 1], [2, 3]], undefined, PACK_REACH)).toEqual([[0, 1], [2, 3]]);
    expect(packsFor([531, 500, 437, 400], [[0, 1], [2, 3]])).toEqual([[0], [1], [2], [3]]);
    // and no pack is longer than the reach
    expect(packsFor([120, 80, 40, 0], null, undefined, PACK_REACH)).toEqual([[0, 1], [2, 3]]);
  });
  it('with no packs before (the gate), everyone counts as together', () => {
    expect(packsFor([125, 100], null)).toEqual([[0, 1]]);
    expect(packsFor([125, 100], [[0], [1]])).toEqual([[0], [1]]);
  });
  it('the same riders and the same packs before give the same packs, and the answer is settled', () => {
    for (const s of [[300, 250, 296, 255], [100, 126, 152, 178], [10, 400, 395, 20], [80, 60, 40, 20]]) {
      for (const prev of [null, ALL4, [[0], [1], [2], [3]], [[0, 2], [1, 3]]]) {
        const once = packsFor(s, prev);
        expect(packsFor(s, prev)).toEqual(once);
        expect(packsFor(s, once), `${s} from ${JSON.stringify(prev)}`).toEqual(once);
        expect(once.flat().sort()).toEqual([0, 1, 2, 3]);
      }
    }
  });
  it('a pack is never longer than one camera holds: a line of riders 25 m apart is not one panel 75 m long', () => {
    const packs = packsFor([175, 150, 125, 100], null);
    expect(packs).toEqual([[0, 1], [2, 3]]);
    for (const p of packsFor([190, 164, 138, 100], ALL4)) expect(spreadOf(p.map((i) => [190, 164, 138, 100][i]))).toBeLessThanOrEqual(SPLIT_AT);
    // three riders 16 m apart: the outer two are 32 m apart, so they are not all one pack; the two who were together stay so
    expect(packsFor([132, 116, 100], [[0, 1], [2]])).toEqual([[0, 1], [2]]);
    expect(packsFor([132, 116, 100], [[0], [1, 2]])).toEqual([[0], [1, 2]]);
  });
  it('riders who were together stay together when somebody else comes near', () => {
    // lane 3 closes on the back of the leading pair: the pair is not broken up to make a new one
    expect(packsFor([200, 175, 170], [[0, 1], [2]])).toEqual([[0, 1], [2]]);
    // ... until the leader is away from both: then the two left behind are one pack
    expect(packsFor([206, 175, 170], [[0, 1], [2]])).toEqual([[0], [1, 2]]);
  });
  it('for two riders it is exactly the split the duel has always had', () => {
    let split = false, packs: number[][] | null = null;
    let splits = 0;
    for (let t = 0; t < 600; t++) {
      const s0 = 100 + t * 1.3 + Math.sin(t / 9) * 40, s1 = 100 + t * 1.3 + Math.cos(t / 14) * 25;
      split = splitFor(spreadOf([s0, s1]), split);
      packs = packsFor([s0, s1], packs);
      expect(packs.length === 2, `at ${t}`).toBe(split);
      expect(packs).toEqual(split ? (s0 >= s1 ? [[0], [1]] : [[1], [0]]) : [[0, 1]]);
      if (split) splits++;
    }
    expect(splits).toBeGreaterThan(50);                        // (the ride really does split and join)
    expect(splits).toBeLessThan(550);
    for (const [gap, was, want] of [[30, false, 1], [30.1, false, 2], [25, true, 2], [25, false, 1], [20, true, 1], [20.1, true, 2]] as const) {
      expect(packsFor([100 + gap, 100], was ? [[0], [1]] : [[0, 1]]).length).toBe(want);
      expect(splitFor(gap, was)).toBe(want === 2);
    }
  });
  it('riders over the line are one pack in the stands, however they glide to a stop', () => {
    const home = [false, true, true, false];
    // lanes 2 and 3 are home, one stopped 50 m past the line and one just over it; lanes 1 and 4 are still riding
    expect(packsFor([700, 950, 901, 690], [[1], [2], [0, 3]], home)).toEqual([[1, 2], [0, 3]]);
    expect(packsFor([700, 950, 901, 690], [[1], [2], [0, 3]])).toEqual([[1], [2], [0, 3]]);      // (not without the flags)
    // a rider still on the hill joins them by distance, like anybody else
    expect(packsFor([880, 950, 901, 690], [[1, 2], [0], [3]], home)).toEqual([[1, 2], [0], [3]]);
    expect(packsFor([882, 920, 901, 690], [[1, 2], [0], [3]], home)).toEqual([[1, 2], [0], [3]]);
    expect(packsFor([902, 920, 905, 690], [[1, 2], [0], [3]], [true, true, true, false])).toEqual([[0, 1, 2], [3]]);
    // nobody home yet: the flags change nothing
    expect(packsFor([300, 250, 296, 255], null, [false, false, false, false])).toEqual([[0, 2], [1, 3]]);
  });
  it('through a whole ride the leaders are on the left: packs never swap places, a rider only changes pack when level with it', () => {
    // four riders at their own paces, passing and re-passing, a frame at a time
    let packs: number[][] | null = null, changes = 0;
    const counts = [0, 0, 0, 0, 0];
    for (let t = 0; t < 6000; t++) {
      const s = [0, 1, 2, 3].map((i) => t * 0.3 + Math.sin(t / (90 + i * 37) + i) * (18 + i * 9));
      const next = packsFor(s, packs);
      // front pack first, and every rider of a pack ahead of every rider of the pack behind it
      for (let k = 1; k < next.length; k++) expect(Math.min(...next[k - 1].map((i) => s[i]))).toBeGreaterThanOrEqual(Math.max(...next[k].map((i) => s[i])));
      for (const p of next) { expect(spreadOf(p.map((i) => s[i]))).toBeLessThanOrEqual(SPLIT_AT); expect([...p].sort((a, b) => a - b)).toEqual(p); }
      if (packs) {
        const was = (i: number) => packs!.findIndex((p) => p.includes(i)), is = (i: number) => next.findIndex((p) => p.includes(i));
        // two riders in different packs before and after are in the same order: nobody swaps panels with anybody
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (was(i) < was(j) && is(i) !== is(j)) expect(is(i), `at ${t}`).toBeLessThan(is(j));
        if (packsKey(next) !== packsKey(packs)) changes++;
      }
      counts[next.length]++;
      packs = next;
    }
    expect(counts[1]).toBeGreaterThan(0); expect(counts[2]).toBeGreaterThan(0); expect(counts[3]).toBeGreaterThan(0);
    expect(changes).toBeLessThan(400);                         // (it changes when riders part and meet, not every frame)
  });
});

describe('a pack and its camera', () => {
  it('the camera stands behind the rider at the back of the pack', () => {
    expect(rearOf([0, 2, 3], [300, 10, 280, 290])).toBe(2);
    expect(rearOf([1], [300, 10])).toBe(1);
    expect(rearOf([0, 1], [100, 100])).toBe(1);
  });
  it('when packs change, a pack behind the same rear rider keeps that camera; riders who pulled away start in their own place', () => {
    const s = [340, 300, 296, 200];
    // the leader pulls away from a pack of three: the two left keep the camera, the leader has a new one
    expect(heirOf([1, 2], s, [[0, 1, 2], [3]])).toBe(0);
    expect(heirOf([0], s, [[0, 1, 2], [3]])).toBe(-1);
    expect(heirOf([3], s, [[0, 1, 2], [3]])).toBe(1);
    // two packs join: the one picture starts from the camera of the pack behind
    expect(heirOf([0, 1, 2, 3], s, [[0, 1, 2], [3]])).toBe(1);
    expect(heirOf([0, 1], [300, 290], [[0], [1]])).toBe(1);
    // a pack the edge guard lets go: the rear rider keeps the camera
    expect([[1], [2]].map((p) => heirOf(p, s, [[0], [1, 2], [3]]))).toEqual([-1, 1]);
    expect(heirOf([0], s, [])).toBe(-1);
  });
  it('a pack its camera cannot hold is drawn a panel a rider, in lane order, in the pack\'s place', () => {
    expect(drawnPacks([[0, 2], [1, 3]], [true, true])).toEqual([[0, 2], [1, 3]]);
    expect(drawnPacks([[0, 2], [1, 3]], [true, false])).toEqual([[0, 2], [1], [3]]);
    expect(drawnPacks([[1, 2, 3], [0]], [false, true])).toEqual([[1], [2], [3], [0]]);
    expect(drawnPacks([[0, 1, 2, 3]], [false])).toEqual([[0], [1], [2], [3]]);
    expect(drawnPacks([[0], [1, 2]], [false, true])).toEqual([[0], [1, 2]]);      // (a rider alone cannot be let go of)
  });
  it('the panels of a frame: one list of rectangles and riders, for the picture and for its edges alike', () => {
    // leaders and chasers, both held: two halves, the leaders on the left
    expect(drawnPanes([[0, 2], [1, 3]], [true, true])).toEqual([{ x: 0, y: 0, w: 0.5, h: 1, riders: [0, 2] }, { x: 0.5, y: 0, w: 0.5, h: 1, riders: [1, 3] }]);
    // three packs and the leading pair let go of by its camera: four panels, the pair's two first (lane order), in a grid
    const loose = drawnPanes([[2, 3], [0], [1]], [false, true, true]);
    expect(loose.map((p) => p.riders)).toEqual([[2], [3], [0], [1]]);
    expect(loose.map((p) => [p.x, p.y, p.w, p.h])).toEqual(panelsFor(4).map((p) => [p.x, p.y, p.w, p.h]));
    // held again: three strips, the pair sharing the first
    const held = drawnPanes([[2, 3], [0], [1]], []);
    expect(held.map((p) => p.riders)).toEqual([[2, 3], [0], [1]]);
    expect(held.map((p) => p.w)).toEqual(panelsFor(3).map((p) => p.w));
    expect(drawnPanes([[0, 1, 2, 3]], [])).toEqual([{ x: 0, y: 0, w: 1, h: 1, riders: [0, 1, 2, 3] }]);
    // every rider is in exactly one panel, whatever is let go of
    for (const h of [[true, true], [false, true], [true, false], [false, false]]) expect(drawnPanes([[0, 2], [1, 3]], h).flatMap((p) => p.riders).sort()).toEqual([0, 1, 2, 3]);
    // the word for a frame's panels changes when a pack is let go of, and only then
    expect(panesKey(loose)).not.toBe(panesKey(held));
    expect(panesKey(drawnPanes([[2, 3], [0], [1]], [true]))).toBe(panesKey(held));
  });
  it('a camera that would have a rider near the edge stands further back, in steps', () => {
    expect(fitBack(0)).toBe(1);
    expect(fitBack(FIT_IN)).toBe(1);
    expect(fitBack(0.9)).toBeCloseTo(0.9 / FIT_IN);
    expect(fitBack(5)).toBe(FIT_MOST);
    expect(fitBack(Infinity)).toBe(FIT_MOST);                  // a rider the camera has passed
    expect(fitBack(NaN)).toBe(FIT_MOST);
    expect(fitBack(0.8, 0.85)).toBe(1);                        // the whole picture waits until a rider is nearer its edge
    expect(fitBack(0.95, 0.85)).toBeCloseTo(0.95 / 0.85);
    // from a distance d a rider at `reach` comes inside after the step (reach falls as the camera backs off)
    for (const reach of [0.8, 1, 1.1]) expect(reach / fitBack(reach)).toBeLessThanOrEqual(FIT_IN + 1e-9);
  });
  it('the same packs have the same word, different packs a different one', () => {
    expect(packsKey([[0, 2], [1, 3]])).toBe(packsKey([[0, 2], [1, 3]]));
    expect(new Set([[[0, 1, 2, 3]], [[0, 1], [2, 3]], [[0], [1, 2, 3]], [[0, 1, 2], [3]], [[0], [1], [2], [3]], [[1], [0], [2, 3]]].map(packsKey)).size).toBe(6);
  });
  it('a panel\'s camera turns to keep its pack in the middle, and leaves a pack that is there alone', () => {
    expect(aimShift([0])).toBe(0);
    expect(aimShift([AIM_IN])).toBe(0);
    expect(aimShift([-AIM_IN])).toBe(0);
    expect(aimShift([0.9])).toBeCloseTo(0.9 - AIM_IN);         // a rider near the right edge: turn right, back to the band
    expect(aimShift([-1.3])).toBeCloseTo(-1.3 + AIM_IN);       // ... one already past the left edge too
    expect(aimShift([0.2, 0.6])).toBeCloseTo(0.4 - (AIM_IN - 0.2));   // a pack: its middle, less its half-width
    expect(aimShift([-0.5, 0.9])).toBeCloseTo(0.2);            // wider than the band: centred
    expect(aimShift([])).toBe(0);
    // after the turn the pack is inside the band (or centred)
    for (const xs of [[0.95], [-0.7, -0.5], [0.1, 0.9], [-1.2, 0.3]]) {
      const turned = xs.map((x) => x - aimShift(xs)), mid = (Math.min(...turned) + Math.max(...turned)) / 2;
      expect(Math.abs(mid)).toBeLessThanOrEqual(Math.max(0, AIM_IN - (Math.max(...xs) - Math.min(...xs)) / 2) + 1e-9);
    }
  });
});

describe('panelsFor: where each pack is drawn', () => {
  const area = (p: { w: number; h: number }) => p.w * p.h;
  it('one pack: the whole picture', () => {
    expect(panelsFor(1)).toEqual([{ x: 0, y: 0, w: 1, h: 1 }]);
  });
  it('two packs: the left and right halves, the leaders on the left', () => {
    expect(panelsFor(2)).toEqual([{ x: 0, y: 0, w: 0.5, h: 1 }, { x: 0.5, y: 0, w: 0.5, h: 1 }]);
  });
  it('three packs: three upright strips, left to right in race order', () => {
    const p = panelsFor(3);
    expect(p).toHaveLength(3);
    p.forEach((pane, i) => { expect(pane.x).toBeCloseTo(i / 3); expect(pane.w).toBeCloseTo(1 / 3); expect([pane.y, pane.h]).toEqual([0, 1]); });
  });
  it('four packs: a 2 by 2 grid, first and second above third and fourth', () => {
    expect(panelsFor(4)).toEqual([{ x: 0, y: 0, w: 0.5, h: 0.5 }, { x: 0.5, y: 0, w: 0.5, h: 0.5 }, { x: 0, y: 0.5, w: 0.5, h: 0.5 }, { x: 0.5, y: 0.5, w: 0.5, h: 0.5 }]);
  });
  it('the panels fill the picture, stay inside it and never overlap', () => {
    for (const n of [1, 2, 3, 4]) {
      const p = panelsFor(n);
      expect(p).toHaveLength(n);
      expect(p.reduce((s, x) => s + area(x), 0)).toBeCloseTo(1);
      for (const a of p) {
        expect(a.x).toBeGreaterThanOrEqual(0); expect(a.y).toBeGreaterThanOrEqual(0);
        expect(a.x + a.w).toBeLessThanOrEqual(1 + 1e-9); expect(a.y + a.h).toBeLessThanOrEqual(1 + 1e-9);
        for (const b of p) if (a !== b) expect(a.x + a.w <= b.x + 1e-9 || b.x + b.w <= a.x + 1e-9 || a.y + a.h <= b.y + 1e-9 || b.y + b.h <= a.y + 1e-9).toBe(true);
      }
    }
  });
  it('the packs of a field take the panels in race order: the leading pack is the first panel', () => {
    const s = [120, 400, 395, 250], packs = packsFor(s, null), panes = panelsFor(packs.length);
    expect(packs).toEqual([[1, 2], [3], [0]]);
    expect(panes.map((p) => p.x)).toEqual([...panes.map((p) => p.x)].sort((a, b) => a - b));
    expect(panes[0].x).toBe(0);
  });
  it('a count out of range is brought into it', () => {
    expect(panelsFor(9)).toHaveLength(4);
    expect(panelsFor(0)).toHaveLength(1);
  });
});

describe('platePlaces: the place on each plate, and on each phone', () => {
  const at = (...s: number[]) => s.map((x) => ({ s: x }));
  it('no place before the gate drops', () => {
    expect(platePlaces(at(0.02, 0, 0.01, 0), false)).toEqual([0, 0, 0, 0]);
    expect(platePlaces(at(0, 0), false)).toEqual([0, 0]);
  });
  it('level riders share a place: off the gate nobody is "4th" by a hair', () => {
    expect(LEVEL_M).toBe(1);
    expect(platePlaces(at(14.2, 14.0, 14.6, 14.3), true)).toEqual([1, 1, 1, 1]);
    expect(platePlaces(at(50, 50), true)).toEqual([1, 1]);
    expect(platePlaces(at(50, 50.99), true)).toEqual([1, 1]);
  });
  it('a clear order is the order', () => {
    expect(platePlaces(at(300, 250, 330, 120), true)).toEqual([2, 3, 1, 4]);
    expect(platePlaces(at(50, 51), true)).toEqual([2, 1]);                    // a metre is not level
    expect(platePlaces(at(90, 60, 30), true)).toEqual([1, 2, 3]);
  });
  it('a chain: each within a metre of the rider ahead shares that rider\'s place, and the next rider back counts them all', () => {
    expect(platePlaces(at(100, 99.4, 98.8, 90), true)).toEqual([1, 1, 1, 4]);
    expect(platePlaces(at(100, 80, 79.5, 60), true)).toEqual([1, 2, 2, 4]);
    expect(platePlaces(at(60, 79.5, 100, 80), true)).toEqual([4, 2, 1, 2]);
  });
  it('riders over the line are placed by their times, ahead of anyone still riding, however near', () => {
    const r = [{ s: 905, done: 61_200 }, { s: 899.8 }, { s: 930, done: 60_050 }, { s: 899.5 }];
    expect(platePlaces(r, true)).toEqual([2, 3, 1, 3]);
    // (a later finisher who has glided further is still behind; the same time shares the place)
    expect(platePlaces([{ s: 940, done: 62_000 }, { s: 910, done: 60_000 }], true)).toEqual([2, 1]);
    expect(platePlaces([{ s: 940, done: 60_000 }, { s: 910, done: 60_000 }, { s: 700 }], true)).toEqual([1, 1, 3]);
  });
  it('only a rider in front alone is marked as leading', () => {
    expect([0, 1].map((i) => leadsAlone([1, 1], i))).toEqual([false, false]);
    expect([0, 1].map((i) => leadsAlone([2, 1], i))).toEqual([false, true]);
    expect([0, 1, 2, 3].map((i) => leadsAlone([1, 2, 2, 4], i))).toEqual([true, false, false, false]);
    expect([0, 1].map((i) => leadsAlone([0, 0], i))).toEqual([false, false]);
  });
});

describe('a camera holds its pack, or the pack is let go', () => {
  const mid = { x: 0, y: 0 };
  it('holds while every rider is inside the edge, and lets go when one passes it', () => {
    expect(holdsAll([mid, { x: EDGE_OUT - 0.01, y: 0.2 }, { x: -0.5, y: -0.3 }], true)).toBe(true);
    expect(holdsAll([mid, { x: EDGE_OUT + 0.01, y: 0 }], true)).toBe(false);
    expect(holdsAll([mid, { x: 0, y: -(EDGE_OUT + 0.01) }], true)).toBe(false);
  });
  it('a rider the camera has passed is not held, wherever the sums put them', () => {
    expect(holdsAll([mid, { x: 0, y: 0, behind: true }], true)).toBe(false);
  });
  it('comes back only when everyone is well inside (no flicker on the edge)', () => {
    expect(EDGE_IN).toBeLessThan(EDGE_OUT);
    const onEdge = [mid, { x: (EDGE_IN + EDGE_OUT) / 2, y: 0 }];
    expect(holdsAll(onEdge, true)).toBe(true);
    expect(holdsAll(onEdge, false)).toBe(false);
    expect(holdsAll([mid, { x: EDGE_IN - 0.01, y: 0 }], false)).toBe(true);
  });
});

describe('chaseRoom: how much further back the one camera stands for a wide field', () => {
  it('nothing for a narrow field', () => {
    expect(chaseRoom(5, 0, 0, 16 / 9)).toBe(0);
  });
  it('more for four across the gate, more again for a field across the whole course, never past the cap', () => {
    const gate = chaseRoom(12, 0, 0, 16 / 9), wide = chaseRoom(18, 0, 0, 16 / 9);
    expect(gate).toBeGreaterThan(2);
    expect(wide).toBeGreaterThan(gate);
    expect(chaseRoom(200, 0, 0, 16 / 9)).toBe(ROOM_MAX);
  });
  it('a narrower window needs more room, a field off to one side too', () => {
    expect(chaseRoom(12, 0, 0, 4 / 3)).toBeGreaterThan(chaseRoom(12, 0, 0, 16 / 9));
    expect(chaseRoom(12, 5, 0, 16 / 9)).toBeGreaterThan(chaseRoom(12, 0, 0, 16 / 9));
  });
  it('a pack in a panel: half the picture needs more room than the whole of it, a wider lens less', () => {
    expect(chaseRoom(8, 0, 0, 8 / 9)).toBeGreaterThan(chaseRoom(8, 0, 0, 16 / 9));
    expect(chaseRoom(8, 0, 0, 8 / 9, 58)).toBeLessThan(chaseRoom(8, 0, 0, 8 / 9));
    expect(chaseRoom(8, 0, 0, 8 / 9, 50)).toBe(chaseRoom(8, 0, 0, 8 / 9));
    expect(chaseRoom(0, 0, 0, 8 / 9, 58)).toBe(0);             // a rider alone in the middle of a half: none
  });
  it('from where it stands, the camera has every rider of a wide field inside the edge', () => {
    // half the picture's width at the back rider, at the narrowest lens, against half the field plus a rider
    for (const width of [8, 12, 16, 18]) for (const aspect of [4 / 3, 16 / 9, 2.1]) {
      const room = chaseRoom(width, 0, 0, aspect);
      if (room >= ROOM_MAX) continue;
      const half = (7.5 + room) * Math.tan((25 * Math.PI) / 180) * aspect;
      expect((width / 2 + 1) / half).toBeLessThan(EDGE_OUT);
    }
  });
});

describe('bibs', () => {
  it('four of them, all different, none a side colour', () => {
    expect(BIBS).toHaveLength(4);
    expect(new Set(BIBS.map((b) => b.hex.toLowerCase())).size).toBe(4);
    for (const b of BIBS) expect(SIDE_COLORS.map((c) => c.toLowerCase())).not.toContain(b.hex.toLowerCase());
    expect(new Set(BIBS.map((b) => b.name)).size).toBe(4);
  });
  it('the type on a bib is readable on it (contrast of 4.5 to 1 or better)', () => {
    const lum = (hex: string) => {
      const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
      return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    };
    for (const b of BIBS) {
      const [hi, lo] = [lum(b.hex), lum(b.ink)].sort((x, y) => y - x);
      expect((hi + 0.05) / (lo + 0.05), b.name).toBeGreaterThanOrEqual(4.5);
    }
  });
  it('a lane has its bib', () => {
    expect([0, 1, 2, 3].map((i) => bibOf(i).name)).toEqual(['gold', 'blue', 'violet', 'ink']);
    expect(bibOf(4)).toBe(BIBS[0]);
  });
  it('a rider keeps the bib they were called in when somebody called with them does not start', () => {
    expect(bibLanes(['a', 'b', 'c', 'd'], ['a', 'b', 'c', 'd'])).toEqual([0, 1, 2, 3]);
    expect(bibLanes(['a', 'c', 'd'], ['a', 'b', 'c', 'd'])).toEqual([0, 2, 3]);       // b did not start: c and d keep violet and ink
    expect(bibLanes(['x', 'y'], [])).toEqual([0, 1]);                                 // the duel: lane order
  });
  it('every lane has a voice of its own', () => {
    expect(LANE_PITCH.slice(0, 2)).toEqual([1, 0.86]);                                // the duel's two, as they were
    expect(new Set(LANE_PITCH).size).toBe(4);
  });
});

describe('lineupGrid: a team before the start', () => {
  it('one row up to four riders, two rows up to eight', () => {
    expect([1, 2, 3, 4].map((n) => lineupGrid(n))).toEqual([{ cols: 1, rows: 1 }, { cols: 2, rows: 1 }, { cols: 3, rows: 1 }, { cols: 4, rows: 1 }]);
    expect([5, 6, 7, 8].map((n) => lineupGrid(n))).toEqual([{ cols: 3, rows: 2 }, { cols: 3, rows: 2 }, { cols: 4, rows: 2 }, { cols: 4, rows: 2 }]);
  });
  it('every rider has a window', () => {
    for (let n = 1; n <= 8; n++) { const g = lineupGrid(n); expect(g.cols * g.rows).toBeGreaterThanOrEqual(n); expect(g.cols).toBeLessThanOrEqual(4); }
  });
});
