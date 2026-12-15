import { describe, expect, it } from 'vitest';
import { DRAW, followThrough, heavyPose, keySpeed, reachAt, windUp } from './fx';

describe('Knockout: a haymaker\'s wind-up is a show (it is the only tell)', () => {
  const p = { kind: 'heavy' as const, at: 1000, lands: 1720 };
  it('winds from 0 to 1 while the arm is drawn back, then it is thrown; a jab and no punch have none', () => {
    expect(windUp(p, 1000)).toEqual({ wind: 0, thrown: false });
    const half = windUp(p, 1000 + 720 * DRAW.heavy.hold / 2);
    expect(half.wind).toBeCloseTo(0.5);
    expect(half.thrown).toBe(false);
    expect(windUp(p, 1000 + 720 * DRAW.heavy.hold + 1)).toEqual({ wind: 1, thrown: true });
    expect(windUp(p, 1720)).toEqual({ wind: 1, thrown: true });
    expect(windUp({ ...p, kind: 'jab' }, 1300)).toEqual({ wind: 0, thrown: false });
    expect(windUp(undefined, 1300)).toEqual({ wind: 0, thrown: false });
  });
  it('loads the elbow, holds the pose and extends fully at impact', () => {
    expect(heavyPose(.4).arm).toBeLessThan(1);
    expect(heavyPose(.56)).toEqual({ coil: 1, arm: 1, drive: 0 });
    expect(heavyPose(.64).drive).toBe(0);
    expect(heavyPose(1).drive).toBe(1);
    expect(keySpeed(1)).toBeGreaterThan(keySpeed(0));
    expect(followThrough(-1, false)).toBe(0);
    expect(followThrough(24, false)).toBe(1);
    expect(followThrough(120, false)).toBeLessThan(1);
    expect(followThrough(290, false)).toBe(0);
    expect(followThrough(290, true)).toBeGreaterThan(0);
    expect(followThrough(404, true)).toBe(0);
    expect(reachAt(p, p.at)).toBeCloseTo(0);
    expect(reachAt(p, p.lands)).toBeCloseTo(1);
    const jab = { kind: 'jab' as const, at: 0, lands: 340 };
    expect(reachAt(jab, 340 * DRAW.jab.hold)).toBeCloseTo(-DRAW.jab.back);  // a jab is as it was
  });
});
