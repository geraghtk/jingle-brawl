import { describe, expect, it } from 'vitest';
import { armOut, DRAW, haymakerShoulder, keySpeed, reachAt, windmill, windUp } from './fx';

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
  it('the arm goes once round, up and back first (away from the other robot), and is home again as the throw starts (no jump); the key races', () => {
    expect(windmill(0)).toBeCloseTo(0);
    expect(windmill(1)).toBeCloseTo(Math.PI * 2);
    expect(windmill(0.3)).toBeGreaterThan(0);                              // the shoulder's angle rises: the glove lifts, it does not drop
    expect(Math.abs(windmill(0.5))).toBeLessThan(Math.PI);                // slow at first: most of the turn comes late
    expect(keySpeed(1)).toBeGreaterThan(keySpeed(0) * 10);
    expect(keySpeed(1, true)).toBe(0);
  });
  it('the whole wind-up is one smooth movement: the shoulder only ever turns one way, in small steps, and the elbow is as it was at both ends', () => {
    let last = haymakerShoulder(p, p.at), biggest = 0;
    for (let now = p.at + 4; now <= p.lands; now += 4) {                   // every 4 ms: finer than any screen
      const a = haymakerShoulder(p, now);
      expect(a).toBeGreaterThanOrEqual(last - 1e-9);                       // never back the way it came (it used to dip first)
      biggest = Math.max(biggest, a - last);
      last = a;
    }
    expect(biggest).toBeLessThan(0.35);                                    // no jump anywhere, the moment it is thrown included
    expect(armOut(0)).toBeCloseTo(0);
    expect(armOut(1)).toBeCloseTo(0);                                      // bent again as it is thrown: no snap
    expect(armOut(0.5)).toBeCloseTo(1);
    expect(reachAt(p, p.at)).toBeCloseTo(0);
    expect(reachAt(p, p.lands)).toBeCloseTo(1);
    const jab = { kind: 'jab' as const, at: 0, lands: 340 };
    expect(reachAt(jab, 340 * DRAW.jab.hold)).toBeCloseTo(-DRAW.jab.back);  // a jab is as it was
  });
});
