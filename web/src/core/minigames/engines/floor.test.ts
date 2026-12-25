// The floor: walking, the drop and its bridge, throwing and catching, a heavy thing between two, the thief.
import { describe, expect, it } from 'vitest';
import { advance, BANK, free, give, heldBy, letGo, nearestFree, pick, shiftFloor, toss, walkerOf } from './floor';
import type { Floor, FloorParams, FloorPlan, Walker } from './floor';

// a room of its own, so a game may move its furniture without touching the engine's tests
const PLAN: FloorPlan = { w: 92, h: 84, top: 17, pit: { x: 40, w: 10 }, bridge: { y: 53, h: 15 }, hole: { x: 27, y: 14 }, solids: [
  { x: 0, y: 17, w: 9, h: 11 }, { x: 0, y: 30, w: 9, h: 11 }, { x: 0, y: 43, w: 9, h: 11 }, { x: 0, y: 56, w: 9, h: 11 },
  { x: 14, y: 75, w: 18, h: 9 }, { x: 61, y: 27, w: 19, h: 11 }, { x: 82, y: 46, w: 10, h: 14 }, { x: 56, y: 74, w: 24, h: 10 }] };
const P: FloorParams = { stepMs: 50, speed: 22, alone: 0.35, pair: 0.85, body: 2.6, reach: 5.5, throwMax: 42, toss: 22, flight: 46, catchR: 5, cone: 0.55, bonkMs: 700, lieMs: 5000, thief: 11, scare: 8, restMs: 4000 };

const man = (id: string, x: number, y: number, o: Partial<Walker> = {}): Walker => ({ id, x, y, dx: 0, dy: 0, fx: 1, fy: 0, movedAt: 0, ...o });
const floor = (...walkers: Walker[]): Floor => ({ asOf: 0, walkers, things: [], restUntil: 0, events: [], n: 0, ids: 0 });
const go = (f: Floor, now: number) => advance(f, now, PLAN, P);
const kinds = (f: Floor) => f.events.map((e) => e.kind);

describe('walking', () => {
  it('goes the way it is pushed, at its speed, and stops at the drop', () => {
    expect(walkerOf(go(floor(man('a', 20, 30, { dx: 1 })), 500), 'a')!.x).toBeCloseTo(20 + P.speed / 2, 1);
    expect(walkerOf(go(floor(man('a', 20, 30, { dx: 1 })), 9000), 'a')!.x).toBeLessThan(PLAN.pit.x);
  });
  it('crosses by the bridge, and a push at the drop near it finds it', () => {
    for (const y of [60, 50]) expect(walkerOf(go(floor(man('a', 30, y, { dx: 1 })), 3000), 'a')!.x).toBeGreaterThan(PLAN.pit.x + PLAN.pit.w);
  });
  it('a walk to a place over the drop goes round by the bridge and never stands in the drop or a table', () => {
    let f = floor(man('a', 13, 22, { goal: { x: 57, y: 33 } }));
    for (let t = 100; t < 9000; t += 100) { f = go(f, t); const w = walkerOf(f, 'a')!; expect(free(PLAN, P, w.x, w.y), `${w.x} ${w.y}`).toBe(true); }
    expect(walkerOf(f, 'a')).toMatchObject({ x: expect.closeTo(57, -1), y: expect.closeTo(33, -1) });
    expect(walkerOf(f, 'a')!.goal).toBeUndefined();
  });
  it('is the same in one go as in many, and never changes the floor it was given', () => {
    const f0 = floor(man('a', 20, 30, { dx: 0.6, dy: 0.8 }), man('b', 60, 60, { goal: { x: 13, y: 22 } })), was = JSON.stringify(f0);
    let f = f0;
    for (let t = 70; t <= 2100; t += 70) f = go(f, t);
    expect(f).toEqual(go(f0, 2100));
    expect(JSON.stringify(f0)).toBe(was);
  });
});

describe('throwing', () => {
  const thrown = (...others: Walker[]) => { const f = floor(man('a', 36, 30), ...others); give(f, f.walkers[0], 'part', 1); toss(f, f.walkers[0], 0, PLAN, P); return f; };
  it('over the drop to a teammate who stands still', () => {
    const f = go(thrown(man('b', 54, 30)), 1500);
    expect(heldBy(f, walkerOf(f, 'b'))).toMatchObject({ what: 'part', kind: 1 });
    expect(walkerOf(f, 'a')!.holds).toBeUndefined();
    expect(kinds(f)).toEqual(['throw', 'catch']);
  });
  it('one who walks off misses it; one with full hands is bumped', () => {
    const f = go(thrown(man('b', 54, 30, { dy: 1 })), 1500);
    expect(kinds(f)).toEqual(['throw', 'land']);
    const g = floor(man('a', 36, 30), man('b', 54, 30));
    toss(g, (give(g, g.walkers[0], 'part', 1), g.walkers[0]), 0, PLAN, P); give(g, g.walkers[1], 'part', 2);
    expect(kinds(go(g, 1500))).toEqual(['throw', 'bonk', 'land']);
  });
  it('into the drop it is lost', () => {
    const f = floor(man('a', 23, 30)); give(f, f.walkers[0], 'part', 1); toss(f, f.walkers[0], 0, PLAN, P);
    const g = go(f, 1500);
    expect(g.things).toEqual([]); expect(kinds(g)).toEqual(['throw', 'lost']);
  });
});

describe('a heavy thing', () => {
  const carried = (push: [number, number][]) => { const f = floor(...push.map(([dx, dy], i) => man('ab'[i], 20, 60, { dx, dy }))); const x = give(f, f.walkers[0], 'body', 0, true); if (f.walkers[1]) pick(f.walkers[1], x); return go(f, 500).things[0].x - 20; };
  it('is far quicker with two, and goes nowhere when they pull apart', () => {
    expect(carried([[1, 0], [1, 0]])).toBeGreaterThan(carried([[1, 0]]) * 2);
    expect(carried([[1, 0]])).toBeGreaterThan(1);
    expect(carried([[1, 0], [-1, 0]])).toBeCloseTo(0);
  });
  it('one letting go leaves it with the other; both, and it is on the floor', () => {
    const f = floor(man('a', 20, 60), man('b', 26, 60)), x = give(f, f.walkers[0], 'body', 0, true);
    pick(f.walkers[1], x); letGo(f, f.walkers[0], PLAN, P);
    expect(x.by).toEqual(['b']);
    letGo(f, f.walkers[1], PLAN, P);
    expect(x).toMatchObject({ by: [], since: 0 });
  });
});

describe('the thief', () => {
  const left = (...w: Walker[]) => { const f = floor(...w); f.things = [{ id: 't', what: 'part', kind: 0, x: 24, y: 40, by: [], since: 0 }]; return f; };
  it('takes what is left lying, and not before its time', () => {
    expect(go(left(man('a', 80, 70)), P.lieMs - 100).thief).toBeUndefined();
    const f = go(left(man('a', 80, 70)), 20_000);
    expect(f.things).toEqual([]); expect(kinds(f)).toEqual(['thief', 'stolen']); expect(f.thief).toBeUndefined();
  });
  it('drops it and runs from somebody who comes near', () => {
    const f = go(left(man('a', 24, 45)), P.lieMs + 4000);
    expect(kinds(f)).toContain('shoo'); expect(f.things).toHaveLength(1);
  });
});

it('a pause moves every time on, and nothing else', () => {
  const f = floor(man('a', 36, 30, { dx: 1 }), man('b', 54, 30)); give(f, f.walkers[1], 'part', 1); toss(f, f.walkers[1], 0, PLAN, P);
  const strip = (x: Floor) => JSON.stringify(shiftFloor(x, 0));
  expect(strip(shiftFloor(go(shiftFloor(f, 5000), 6500), -5000))).toBe(strip(go(f, 1500)));
});
it('the nearest free place is free', () => { for (let x = 0; x <= PLAN.w; x += 7) for (let y = 0; y <= PLAN.h; y += 7) { const q = nearestFree(PLAN, P, { x, y }); expect(free(PLAN, P, q.x, q.y)).toBe(true); } });

describe('the way round', () => {
  const dry = (q: { x: number; y: number }) => q.x <= PLAN.pit.x - 2 || q.x >= PLAN.pit.x + PLAN.pit.w + 2 || (q.y > PLAN.bridge.y && q.y < PLAN.bridge.y + PLAN.bridge.h);
  it('from any place to any other, round every table, and never through one or over the drop', () => {
    const spots = [[12, 22], [12, 61], [23, 72], [36, 30], [57, 33], [70, 42], [84, 33], [78, 53], [68, 71], [88, 64]].map(([x, y]) => nearestFree(PLAN, P, { x, y }));
    for (const a of spots) for (const b of spots) {
      let f = floor(man('a', a.x, a.y, { goal: { ...b } }));
      for (let t = 50; t <= 12000 && walkerOf(f, 'a')!.goal; t += 50) { f = go(f, t); const w = walkerOf(f, 'a')!; expect(free(PLAN, P, w.x, w.y) && dry(w), `${w.x} ${w.y}`).toBe(true); }
      expect(Math.hypot(walkerOf(f, 'a')!.x - b.x, walkerOf(f, 'a')!.y - b.y), `${JSON.stringify(a)} to ${JSON.stringify(b)}`).toBeLessThan(2);
    }
  });
  it('two with a heavy thing keep their feet dry and out of the tables', () => {
    for (const push of [{ dx: 1, dy: 0 }, { dx: 0.7, dy: -0.7 }, { dx: -1, dy: 0 }]) {
      let f = floor(man('a', 25, 40, push), man('b', 25, 40, push));
      pick(f.walkers[1], give(f, f.walkers[0], 'body', 0, true));
      for (let t = 50; t < 5000; t += 50) { f = go(f, t); for (const w of f.walkers) expect(free(PLAN, P, w.x, w.y) && dry(w), `${w.x} ${w.y}`).toBe(true); }
    }
    expect(BANK).toBeGreaterThan(1);
  });
});
