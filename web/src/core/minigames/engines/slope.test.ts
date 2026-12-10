// The slope engine: one course and one run of presses is one race; a lean holds the line through a turn; oversteer
// is the sharpest lean and loses speed; a jump pops by how near its lip the button was pressed.
import { describe, expect, it } from 'vitest';
import { courseOf } from '../snowcross/course';
import { advance, canPop, DEFAULT_SLOPE as P, gradeOf, jumpFor, leader, leanOf, msToLip, newRace, pop, placeOf, riderAt, shiftRace, standing, steer } from './slope';
import type { Race, Rider } from './slope';

const C = courseOf(2);
const run = (race: Race, ms: number) => advance(race, race.asOf + ms, C, P);
/** Rider 0 ridden to just before the lip of jump `j`, pressing Jump `early` ms before it (null: never). */
function overJump(j: number, early: number | null): { race: Race; top: number; landed: Race } {
  let race = newRace(0, P);
  for (let t = 50; t < 120_000; t += 50) {
    race = advance(race, t, C, P);
    const ms = msToLip(race, 0, j, t, C);
    if (early != null && ms <= early && race.r[0].pop == null && race.r[0].tried !== j && jumpFor(race, 0, C) === j) race = pop(race, 0, t, C, P);
    if (race.r[0].tried === j && race.r[0].z != null) break;
  }
  let top = 0, landed = race;
  for (let k = 0; k < 200 && landed.r[0].z != null; k++) { landed = run(landed, 50); top = Math.max(top, landed.r[0].z ?? 0); }
  return { race, top, landed };
}

describe('the slope engine', () => {
  it('the same course and the same presses are the same race, however often it is brought up to date', () => {
    const once = advance(steer(newRace(0, P), 0, 2), 20_000, C, P);
    let often = steer(newRace(0, P), 0, 2);
    for (let t = 130; t <= 20_000; t += 130) often = advance(often, t, C, P);
    often = advance(often, 20_000, C, P);
    expect(often).toEqual(once);
    expect(once.asOf).toBe(20_000);
  });

  it('riders left alone get down the hill: nobody stops, and the netting is as far out as anyone goes', () => {
    let race = newRace(0, P), far = 0;
    for (let t = 1000; t <= 140_000 && !(race.r[0].done && race.r[1].done); t += 1000) {
      race = advance(race, t, C, P);
      far = Math.max(far, Math.abs(race.r[0].x), Math.abs(race.r[1].x));
    }
    expect(race.r[0].done).toBeGreaterThan(0);
    expect(race.r[1].done).toBeGreaterThan(0);
    expect(far).toBeLessThanOrEqual(C.half + P.fence + 1e-6);
  });

  it('a lean is an angle across the course: 2 leans further than 1, 3 furthest, and the board comes round to it', () => {
    expect(leanOf(0, P)).toBe(0);
    expect(leanOf(2, P)).toBeGreaterThan(leanOf(1, P));
    expect(leanOf(3, P)).toBeGreaterThan(leanOf(2, P));
    expect(leanOf(-2, P)).toBe(-leanOf(2, P));
    const right = run(steer(newRace(0, P), 0, 1), 2000), left = run(steer(newRace(0, P), 0, -1), 2000);
    expect(right.r[0].th).toBeCloseTo(leanOf(1, P), 5);
    expect(right.r[0].x).toBeGreaterThan(-2.5);
    expect(left.r[0].x).toBeLessThan(-2.5);
    expect(steer(newRace(0, P), 1, 9).r[1].steer).toBe(3);
  });

  it('oversteer moves across the course fastest and loses speed while it is held; a carve keeps it', () => {
    const carve = run(steer(newRace(0, P), 0, 2), 1500), over = run(steer(newRace(0, P), 0, 3), 1500), straight = run(newRace(0, P), 1500);
    expect(over.r[0].x).toBeGreaterThan(carve.r[0].x);
    expect(over.r[0].v).toBeLessThan(carve.r[0].v * 0.9);
    expect(carve.r[0].v).toBeCloseTo(straight.r[0].v, 5);
  });

  it('a turn carries a rider outward, and leaning into it holds the line', () => {
    // the first turn of this course: ride to it, then through it with and without a lean
    const turn = C.pieces.findIndex((p) => p.curve !== 0), into = Math.sign(C.pieces[turn].curve);
    let at = newRace(0, P);
    while (at.r[0].s < C.starts[turn]) at = run(at, 50);
    const x0 = at.r[0].x;
    const idle = run(at, 2000), held = run(steer(at, 0, into), 2000);
    expect((idle.r[0].x - x0) * into).toBeLessThan(-2);
    expect(Math.abs(held.r[0].x - x0)).toBeLessThan(Math.abs(idle.r[0].x - x0));
  });

  it('past the edge the soft snow takes speed and eases the rider back', () => {
    let race = newRace(0, P);
    race = { ...race, r: [{ ...race.r[0], x: C.half + 3, v: 15 }, { ...race.r[1], v: 15 }] };
    const after = run(race, 1000);
    expect(after.r[0].v).toBeLessThan(after.r[1].v - 3);
    expect(after.r[0].x).toBeLessThan(C.half + 3);
    expect(after.r[0].v).toBeGreaterThanOrEqual(P.minSpeed);
  });

  it('Jump at the lip is perfect and flies highest; early is less; nowhere near a jump is nothing and a short wait', () => {
    const plain = overJump(0, null), perfect = overJump(0, 60), early = overJump(0, 330);
    expect(perfect.race.events.find((e) => e.kind === 'pop')!.grade).toBe('perfect');
    expect(['good', 'early']).toContain(early.race.events.find((e) => e.kind === 'pop')!.grade);
    expect(perfect.top).toBeGreaterThan(early.top);
    expect(early.top).toBeGreaterThan(plain.top);
    // a popped jump keeps its speed on landing; one that was not lands flat
    expect(perfect.landed.r[0].v).toBeGreaterThan(plain.landed.r[0].v + 1);
    expect(perfect.landed.events.some((e) => e.kind === 'land' && e.q === 1)).toBe(true);

    const miss = pop(run(newRace(0, P), 1000), 0, 1000, C, P);
    expect(miss.events[miss.events.length - 1]).toMatchObject({ kind: 'pop', grade: 'miss', q: 0 });
    expect(canPop(miss, 0, 1000 + P.lockMs - 1)).toBe(false);
    expect(canPop(miss, 0, 1000 + P.lockMs)).toBe(true);
    expect(gradeOf(1, true, P)).toBe('perfect');
    expect(gradeOf(0.2, true, P)).toBe('early');
    expect(gradeOf(0.2, false, P)).toBe('late');
  });

  it('one press a jump: a second press for the same lip does not count', () => {
    let race = newRace(0, P), t = 50;
    for (; t < 60_000; t += 50) { race = advance(race, t, C, P); if (msToLip(race, 0, 0, t, C) <= 300) break; }
    race = pop(race, 0, t, C, P);
    const q = race.r[0].pop!.q;
    const again = pop(race, 0, t + 20, C, P);
    expect(again.r[0].pop!.q).toBe(q);
    expect(again.events[again.events.length - 1].grade).toBe('miss');
  });

  it('riders side by side push apart and neither loses speed', () => {
    let race = newRace(0, P);
    race = { ...race, r: [{ ...race.r[0], x: -0.3, v: 14 }, { ...race.r[1], x: 0.3, v: 14 }] };
    const after = run(race, 50);
    expect(after.r[1].x - after.r[0].x).toBeGreaterThanOrEqual(P.bumpWide);
    expect(after.r[0].v).toBeCloseTo(after.r[1].v, 5);
    expect(after.events.some((e) => e.kind === 'bump')).toBe(true);
    const alone = run({ ...race, r: [race.r[0], { ...race.r[1], x: 6 }] }, 50);
    expect(after.r[0].v).toBeCloseTo(alone.r[0].v, 5);
  });

  it('the slipstream: close behind the other in their line is quicker; beside them or far back is not', () => {
    const base = newRace(0, P);
    const at = (gap: number, aside: number) => run({ ...base, r: [{ ...base.r[0], s: 100, x: 0, v: 15 }, { ...base.r[1], s: 100 + gap, x: aside, v: 15 }] }, 1000).r[0].v;
    const alone = at(60, 0);
    expect(at(8, 0)).toBeGreaterThan(alone + 0.8);
    expect(at(8, 5)).toBeCloseTo(alone, 5);
    expect(at(1, 4)).toBeCloseTo(alone, 5);
  });

  it('the line: the first across is ahead, told apart within a step; a pause moves every time on', () => {
    let race = newRace(0, P);
    race = { ...race, r: [{ ...race.r[0], s: C.length - 3, v: 18 }, { ...race.r[1], s: C.length - 3.5, v: 18 }] };
    const over = run(race, 400);
    expect(over.r[0].done).toBeLessThan(over.r[1].done!);
    expect(leader(over)).toBe(0);
    expect(leader(newRace(0, P))).toBeNull();
    const shifted = shiftRace({ ...over, r: [{ ...over.r[0], lockUntil: 900 }, over.r[1]] }, 5000);
    expect(shifted.asOf).toBe(over.asOf + 5000);
    expect(shifted.r[0].done).toBe(over.r[0].done! + 5000);
    expect(shifted.r[0].lockUntil).toBe(5900);
    expect(shifted.events[0].at).toBe(over.events[0].at + 5000);
  });

  it('between two steps a picture puts a rider a little further on', () => {
    const race = run(newRace(0, P), 3000);
    expect(riderAt(race, 0, race.asOf, C)).toEqual(race.r[0]);
    expect(riderAt(race, 0, race.asOf + 25, C).s).toBeGreaterThan(race.r[0].s);
    expect(riderAt(race, 0, race.asOf + 25, C).s).toBeLessThan(run(race, 50).r[0].s + 0.5);
  });
});

describe('the slope engine with three and four riders', () => {
  /** A race of `n` with each rider changed by `to` (index order). */
  const put = (n: number, to: Partial<Rider>[]): Race => { const race = newRace(0, P, n); return { ...race, r: race.r.map((r, i) => ({ ...r, ...to[i] })) }; };

  it('three and four riders start in their gates, get down the hill left alone, and nobody passes the netting', () => {
    expect(newRace(0, P).r.map((r) => r.x)).toEqual([-2.5, 2.5]);
    expect(newRace(0, P, 3).r.map((r) => r.x)).toEqual([-4, 0, 4]);
    expect(newRace(0, P, 4).r.map((r) => r.x)).toEqual([-6, -2, 2, 6]);
    for (const n of [3, 4]) {
      let race = newRace(0, P, n), far = 0;
      expect(race.r.every((r) => Math.abs(r.x) < C.half)).toBe(true);
      for (let t = 1000; t <= 140_000 && !race.r.every((r) => r.done); t += 1000) {
        race = advance(race, t, C, P);
        far = Math.max(far, ...race.r.map((r) => Math.abs(r.x)));
      }
      expect(race.r).toHaveLength(n);
      for (const r of race.r) expect(r.done).toBeGreaterThan(0);
      expect(far).toBeLessThanOrEqual(C.half + P.fence + 1e-6);
    }
  });

  it('four riders and the same presses are the same race, however often it is brought up to date', () => {
    const start = () => steer(steer(steer(newRace(0, P, 4), 0, 2), 2, -1), 3, -3);
    const once = advance(start(), 20_000, C, P);
    let often = start();
    for (let t = 130; t <= 20_000; t += 130) often = advance(often, t, C, P);
    often = advance(often, 20_000, C, P);
    expect(often).toEqual(once);
    expect(once.r).toHaveLength(4);
    expect(once.r[3].s).not.toBe(once.r[1].s);
  });

  it('the slipstream comes from any rider ahead, and two ahead tow no harder than one', () => {
    const away = { s: 20, x: 8, v: 15 }, me = { s: 100, x: 0, v: 15 };
    const v0 = (to: Partial<Rider>[]) => run(put(to.length, to), 1000).r[0].v;
    const alone = v0([me, away, { ...away, x: -8 }]);
    // behind the third rider only
    const behindLast = v0([me, away, { s: 108, x: 0, v: 15 }]);
    expect(behindLast).toBeGreaterThan(alone + 0.8);
    const one = v0([me, { s: 106, x: -1, v: 15 }, { ...away, x: -8 }, away]);
    const two = v0([me, { s: 106, x: -1, v: 15 }, { s: 112, x: 1, v: 15 }, away]);
    expect(one).toBeGreaterThan(alone + 0.8);
    expect(two).toBeCloseTo(one, 9);
  });

  it('three abreast push apart, and riders 1 and 2 bump each other', () => {
    const three = run(put(3, [{ x: -0.8, v: 14 }, { x: 0, v: 14 }, { x: 0.8, v: 14 }]), 500);
    const [a, b, c] = three.r.map((r) => r.x);
    expect(b - a).toBeGreaterThanOrEqual(P.bumpWide - 1e-9);
    expect(c - b).toBeGreaterThanOrEqual(P.bumpWide - 1e-9);
    expect(three.r[0].v).toBeCloseTo(three.r[2].v, 5);

    const level = run(put(3, [{ x: -6, v: 14 }, { x: 2, v: 14 }, { x: 2.6, v: 14 }]), 50);
    expect(level.r[2].x - level.r[1].x).toBeGreaterThanOrEqual(P.bumpWide);
    expect(level.r[0].x).toBeCloseTo(-6, 5);
    expect(level.events.filter((e) => e.kind === 'bump')).toMatchObject([{ who: 2 }]);
    const behind = run(put(3, [{ x: -6, v: 14 }, { s: 9, x: 2, v: 14 }, { s: 10, x: 2.6, v: 14 }]), 50);
    expect(behind.events.filter((e) => e.kind === 'bump')).toMatchObject([{ who: 1 }]);
  });

  it('the standing: finishers before riders, by time, then by distance; riders exactly level share the better place', () => {
    const race = put(4, [{ s: 50 }, { s: C.length + 1, done: 9000 }, { s: C.length + 2, done: 8000 }, { s: 70 }]);
    expect(standing(race)).toEqual([2, 1, 3, 0]);
    expect([0, 1, 2, 3].map((i) => placeOf(race, i))).toEqual([4, 2, 1, 3]);
    expect(leader(race)).toBe(2);

    const level = put(4, [{ s: 50 }, { s: C.length + 1, done: 9000 }, { s: C.length + 2, done: 8000 }, { s: 50 }]);
    expect(standing(level)).toEqual([2, 1, 0, 3]);
    expect([0, 1, 2, 3].map((i) => placeOf(level, i))).toEqual([3, 2, 1, 3]);

    const tied = put(3, [{ s: C.length + 1, done: 8000 }, { s: 90 }, { s: C.length + 3, done: 8000 }]);
    expect(standing(tied)).toEqual([0, 2, 1]);
    expect([0, 1, 2].map((i) => placeOf(tied, i))).toEqual([1, 3, 1]);
    expect(leader(tied)).toBeNull();

    const gates = newRace(0, P, 4);
    expect(standing(gates)).toEqual([0, 1, 2, 3]);
    expect([0, 1, 2, 3].map((i) => placeOf(gates, i))).toEqual([1, 1, 1, 1]);
    expect(leader(gates)).toBeNull();
    expect(leader(put(3, [{ s: 10 }, { s: 10 }, { s: 30 }]))).toBe(2);
  });

  it('the fourth rider steers, jumps, is pictured and is paused like any other', () => {
    const start = run(newRace(0, P, 4), 1000);
    const leaning = steer(start, 3, -9);
    expect(leaning.r.map((r) => r.steer)).toEqual([0, 0, 0, -3]);
    expect(run(leaning, 1000).r[3].x).toBeLessThan(run(start, 1000).r[3].x - 0.5);

    const miss = pop(start, 3, 1000, C, P);
    expect(miss.r).toHaveLength(4);
    expect(miss.events[miss.events.length - 1]).toMatchObject({ kind: 'pop', who: 3, grade: 'miss' });
    expect(canPop(miss, 3, 1000 + P.lockMs - 1)).toBe(false);
    expect(canPop(miss, 2, 1000)).toBe(true);
    expect(jumpFor(start, 3, C)).toBe(0);
    expect(msToLip(start, 3, 0, 1000, C)).toBeGreaterThan(0);

    const shifted = shiftRace({ ...miss, r: miss.r.map((r, i) => (i === 3 ? { ...r, done: 700 } : r)) }, 5000);
    expect(shifted.r).toHaveLength(4);
    expect(shifted.r[3].lockUntil).toBe(1000 + P.lockMs + 5000);
    expect(shifted.r[3].done).toBe(5700);
    expect(shifted.r[2].lockUntil).toBeUndefined();

    expect(riderAt(start, 3, start.asOf, C)).toEqual(start.r[3]);
    expect(riderAt(start, 3, start.asOf + 25, C).s).toBeGreaterThan(start.r[3].s);
    expect(riderAt(start, 3, start.asOf + 25, C).x).toBeCloseTo(start.r[3].x, 1);
  });

  it('six events are kept for each rider in the race', () => {
    const pressed = (n: number) => { let race = newRace(0, P, n); for (let k = 0; k < 40; k++) race = pop(race, n - 1, k * 10, C, P); return race; };
    expect(pressed(2).events).toHaveLength(12);
    expect(pressed(4).events).toHaveLength(24);
    expect(pressed(4).n).toBe(40);
  });
});
