import { describe, expect, it } from 'vitest';
import { climbArm, STACK, stackOffset, WALL_CENTER, BODY, fallLean, hangAt, hipSpring, santaPose, JOIN_AT, LANDING_FRESH_MS, PUNCH_MS, punchAt, ROPE, SPLIT_AT, splitFor, STRIPS, touchdown, VAULT_ACROSS, VAULT_CLEAR, vaultAt } from './fx';

describe('Mecha Santa V3', () => {
  it('turns toward the audience, focuses on the climb and reacts to a fall or win', () => {
    const rest = santaPose(undefined, null, 0, false, false);
    expect(rest.yaw).toBeCloseTo(-35 * Math.PI / 180);
    const climb = santaPose('rung', null, 0, false, true);
    expect(climb.yaw).toBeGreaterThan(rest.yaw);
    expect(climb.brow).toBeLessThan(0);
    expect(santaPose('step', null, 0, false, false).lift).toBeLessThan(0);
    expect(santaPose(undefined, 'topple', 0, false, false).smile).toBeLessThan(rest.smile);
    expect(santaPose(undefined, null, -.5, false, false).brow).toBeGreaterThan(0);
    expect(santaPose(undefined, null, 0, true, false).yaw).toBeLessThan(rest.yaw);
    const boost = santaPose('boost', null, 0, false, false);
    expect(boost.smile).toBeGreaterThan(rest.smile);
    expect(boost.aerial).toBeGreaterThan(santaPose('jump', null, 0, false, false).aerial);
  });

  it('absorbs a jump more than a step, rebounds and keeps climbing contacts fixed', () => {
    const jump = { kind: 'jump' as const, leg: 1, at: 1000, lands: 1300 };
    expect(hipSpring(null, 1390)).toBe(0);
    for (const t of [1299, 1300, 1660]) expect(hipSpring(jump, t)).toBe(0);
    const step = hipSpring({ ...jump, kind: 'step' }, 1390);
    expect(step).toBeGreaterThan(0);
    expect(hipSpring(jump, 1390)).toBeGreaterThan(step);
    expect(hipSpring(jump, 1570)).toBeLessThan(0);
    for (const kind of ['pull', 'rung'] as const) expect(hipSpring({ ...jump, kind }, 1390)).toBe(0);
  });
});

describe('Mecha Santa: the camera punch', () => {
  it('starts down by its size, dies away, and is still at the end', () => {
    expect(punchAt(0.4, 0)).toBeCloseTo(-0.4);
    const early = Math.max(...Array.from({ length: 10 }, (_, k) => Math.abs(punchAt(0.4, k * 10))));
    const late = Math.max(...Array.from({ length: 10 }, (_, k) => Math.abs(punchAt(0.4, PUNCH_MS - 100 + k * 10))));
    expect(late).toBeLessThan(early / 10);
    expect(punchAt(0.4, PUNCH_MS)).toBe(0);
    expect(punchAt(0.4, -5)).toBe(0);
    expect(punchAt(0, 50)).toBe(0);
  });
  it('bounces: it goes above its mark as well as below', () => {
    const ys = Array.from({ length: 50 }, (_, k) => punchAt(1, k * 10));
    expect(Math.min(...ys)).toBeLessThan(0);
    expect(Math.max(...ys)).toBeGreaterThan(0.1);
  });
});

describe('Mecha Santa: when a foot comes down', () => {
  const step = { kind: 'step' as const, leg: 1, at: 1000, lands: 1300 };
  it('watches a move while it is in the air', () => {
    expect(touchdown(null, step, 1100)).toEqual({ air: step, landed: null });
    expect(touchdown(step, step, 1200)).toEqual({ air: step, landed: null });
  });
  it('lands once: when its time has come, or the view has already moved on', () => {
    expect(touchdown(step, step, 1300)).toEqual({ air: null, landed: step });
    expect(touchdown(null, step, 1320)).toEqual({ air: null, landed: null });
    expect(touchdown(step, undefined, 1310).landed).toEqual(step);
    const next = { kind: 'step' as const, leg: 0, at: 1310, lands: 1610 };
    expect(touchdown(step, next, 1320)).toEqual({ air: next, landed: step });
  });
  it('does not land a move a topple cut short, or one that is old news', () => {
    expect(touchdown(step, undefined, 1200).landed).toBeNull();
    expect(touchdown(step, undefined, 1310, 'topple').landed).toBeNull();
    expect(touchdown(step, undefined, 1300 + LANDING_FRESH_MS).landed).toBeNull();
  });
});

describe('Mecha Santa: the split picture', () => {
  it('splits when one robot is too far behind for one camera, and joins only once they are well within range', () => {
    expect(splitFor(SPLIT_AT - 0.1, false)).toBe(false);
    expect(splitFor(SPLIT_AT + 0.1, false)).toBe(true);
    expect(splitFor(-(SPLIT_AT + 0.1), false)).toBe(true);                // whichever is in front
    expect(splitFor(SPLIT_AT - 1, true)).toBe(true);                      // between the two marks it stays as it is: no flicker
    expect(splitFor(JOIN_AT + 0.1, true)).toBe(true);
    expect(splitFor(JOIN_AT - 0.1, true)).toBe(false);
    expect(JOIN_AT).toBeLessThan(SPLIT_AT);
  });

  it('the two strips sit one above the other, clear of the panels above and the course bar below', () => {
    const [a, b] = STRIPS;
    expect(a.top).toBeGreaterThanOrEqual(0.2);
    expect(a.top + a.height).toBeCloseTo(b.top);
    expect(b.top + b.height).toBeLessThanOrEqual(0.92);
    expect(a.height).toBeCloseTo(b.height);
  });

  it('a robot on a rope hangs under the pivot and swings back and forward the same distance', () => {
    expect(.24 * Math.cos(ROPE.arm) + 1.3 * Math.sin(ROPE.arm)).toBeCloseTo(0);
    expect((.95 + 1.04 + Math.hypot(.24, 1.3)) * .9).toBeCloseTo(ROPE.hands, 2);
    expect(hangAt(0).dx).toBeCloseTo(0);
    expect(hangAt(1).dx).toBeCloseTo(-hangAt(-1).dx);
    expect(hangAt(1).dx).toBeGreaterThan(1.5);
    expect(hangAt(0).y).toBeLessThan(hangAt(1).y);                        // lowest in the middle of the swing
    expect(hangAt(0).y).toBeCloseTo(ROPE.pivotY - ROPE.length - ROPE.hands);
    // its hands are on the end of the rope wherever it is in the swing (they used to hold air beside it)
    for (const s of [-1, -0.4, 0, 0.6, 1]) {
      const h = hangAt(s);
      expect(h.dx + Math.sin(h.lean) * ROPE.hands).toBeCloseTo(Math.sin(h.angle) * ROPE.length);
      expect(h.y + Math.cos(h.lean) * ROPE.hands).toBeCloseTo(ROPE.pivotY - Math.cos(h.angle) * ROPE.length);
      expect(h.y).toBeGreaterThan(-0.2);                                   // and its feet stay clear of the roofs either side
    }
    expect(hangAt(5)).toEqual(hangAt(1));                                 // never past its reach
  });
});

describe('Mecha Santa: over the top of a stack', () => {
  it('extends both grippers toward the rungs throughout a heave', () => {
    for (const high of [false, true]) for (const stepping of [false, true]) {
      const rest = climbArm(high, stepping, false, .5);
      const raised = climbArm(high, stepping, true, .5);
      expect(raised > rest).toBe(stepping);
      expect(climbArm(high, stepping, true, 1)).toBeCloseTo(rest);
      // At full reach the claw tips must clear the front of the cockpit.
      expect((.24 * Math.cos(raised) + 1.3 * Math.sin(raised)) * .9 + .24).toBeGreaterThan(.99);
    }
  });
  it('leaves the cab and parcels clear of the bricks without moving distant runners', () => {
    const distance = 3.5 * .62;
    expect(stackOffset(-2, distance)).toBe(-2);
    expect(STACK.face - stackOffset(0, distance)).toBeGreaterThan(1.3);
    expect(stackOffset(distance, distance) - STACK.face - STACK.width).toBeGreaterThan(1.3);
    expect(stackOffset(distance + 2, distance)).toBeCloseTo(distance + 2);
    expect(WALL_CENTER - .26).toBeGreaterThan(.92);
  });
  it('goes across the top clear of it, and only then down the far side: never through it', () => {
    const top = 3.1;
    // all the way across while it is still above the top
    for (let f = 0; f < VAULT_ACROSS; f += 0.05) expect(vaultAt(f, top).y, `f ${f}`).toBeGreaterThanOrEqual(top + VAULT_CLEAR - 1e-9);
    expect(vaultAt(VAULT_ACROSS, top).over).toBe(1);
    // then straight down: it is already across, and it only gets lower
    let last = Infinity;
    for (let f = VAULT_ACROSS; f <= 1.0001; f += 0.05) { const v = vaultAt(f, top); expect(v.over).toBe(1); expect(v.y).toBeLessThanOrEqual(last + 1e-9); last = v.y; }
    expect(vaultAt(1, top).y).toBeCloseTo(0);
    expect(vaultAt(0, top)).toMatchObject({ over: 0 });
    expect(vaultAt(0.3, top).over).toBeCloseTo(0.5);
  });
});

describe('Mecha Santa: falling over beside a wall', () => {
  const wall = (at: number, rows = 4) => ({ from: at + WALL_CENTER - .26, to: at + WALL_CENTER + .26, top: rows * 0.42 });
  // every point of its body (from the hips up), as it lies at that lean, is clear of the bricks
  const clear = (x: number, lean: number, s: { from: number; to: number; top: number }) => {
    for (let d = BODY.from; d <= BODY.tall; d += 0.05) {
      const px = x + d * Math.sin(lean), py = d * Math.cos(Math.abs(lean));
      if (py <= s.top + BODY.thick && px + BODY.thick > s.from && px - BODY.thick < s.to) return false;
    }
    return true;
  };
  it('lies flat on an open roof, the way it fell', () => {
    expect(fallLean(5, 1, 1.5, [])).toBeCloseTo(1.5);
    expect(fallLean(5, -1, 1.5, [])).toBeCloseTo(-1.5);
    expect(fallLean(5, 1, 1.5, [wall(20)])).toBeCloseTo(1.5);
  });
  it('right at a wall it falls back off it instead of through it (Kevin: it showed through the wall)', () => {
    const lean = fallLean(10, 1, 1.5, [wall(10)]);
    expect(lean).toBeLessThan(-1.4);
    expect(clear(10, lean, wall(10))).toBe(true);
  });
  it('a little way back from a wall it never reaches into it, whichever way it lies', () => {
    for (const gap of [0, 0.5, 1, 1.5, 2, 2.5, 3]) for (const fell of [1, -1]) {
      const solids = [wall(10), { from: 10 - gap - 3.2, to: 10 - gap - 2.7, top: 3.5 }];
      const lean = fallLean(10 - gap, fell, 1.5, solids);
      for (const s of solids) expect(clear(10 - gap, lean, s)).toBe(true);
    }
  });
});
