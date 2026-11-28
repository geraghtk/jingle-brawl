import { describe, expect, it } from 'vitest';
import { SPIN_MS, WHEEL_HOLD_MS } from '../core/duelgame';
import { EDGE_MARGIN, finalAngle, landShare, overshoot, pegsPassed, pointerPush, restAngle, SETTLE_MS, sliceAt, WIND_MS, wheelAngle, wheelPhase } from './wheelMotion';

const T0 = 1_764_000_000_000;
const spins = function* () {
  for (let n = 1; n <= 16; n++) for (let index = 0; index < n; index++) for (const k of [0, 1, 7, 4321]) yield { n, index, spunAt: T0 + k * 997 + n * 13 };
};
const mod = (a: number, m: number) => ((a % m) + m) % m;

describe('the duel wheel motion', () => {
  it('stops on the winning slice for every count and every winner, clear of its edges', () => {
    for (const f of spins()) {
      const seg = 360 / f.n;
      for (const dt of [SPIN_MS, SPIN_MS + 1, SPIN_MS + 10_000]) {
        const a = wheelAngle(f, f.spunAt + dt);
        expect(sliceAt(a, f.n), `${f.n}/${f.index}`).toBe(f.index);
        const share = mod(-a, seg) / seg;
        if (f.n > 1) { expect(share).toBeGreaterThanOrEqual(EDGE_MARGIN - 1e-9); expect(share).toBeLessThanOrEqual(1 - EDGE_MARGIN + 1e-9); }
      }
      expect(wheelAngle(f, f.spunAt + SPIN_MS)).toBe(finalAngle(f));
    }
  });

  it('stays on the winning slice through the creep past the stop and the settle back', () => {
    for (const f of spins()) {
      for (let t = SPIN_MS - SETTLE_MS; t <= SPIN_MS; t += 8) expect(sliceAt(wheelAngle(f, f.spunAt + t), f.n), `${f.n}/${f.index} at ${t}`).toBe(f.index);
    }
  });

  it('where it stops inside the slice is seeded by the spin: the same everywhere, not always the middle', () => {
    const shares = new Set<number>();
    for (let k = 0; k < 40; k++) shares.add(Math.round(landShare({ n: 6, index: 2, spunAt: T0 + k * 1013 }) * 100));
    expect(shares.size).toBeGreaterThan(10);
    expect(landShare({ n: 1, index: 0, spunAt: T0 })).toBe(0.5);
  });

  it('is continuous: no jump between two frames (16 ms apart), and no sudden change of speed', () => {
    for (const f of spins()) {
      let prev = wheelAngle(f, f.spunAt - 16), prevStep = 0;
      for (let t = 0; t <= SPIN_MS + 64; t += 16) {
        const a = wheelAngle(f, f.spunAt + t);
        const step = a - prev;
        expect(Math.abs(step), `${f.n}/${f.index} at ${t}`).toBeLessThan(24);           // under 1500 deg/s at the fastest
        expect(Math.abs(step - prevStep), `${f.n}/${f.index} at ${t}`).toBeLessThan(5);  // the speed changes smoothly too
        prev = a; prevStep = step;
      }
    }
  });

  it('winds back a little, then only goes forward, apart from the small settle at the end', () => {
    for (const f of spins()) {
      const at = (t: number) => wheelAngle(f, f.spunAt + t);
      expect(at(WIND_MS)).toBeLessThan(restAngle(f.n));
      expect(restAngle(f.n) - at(WIND_MS)).toBeLessThan(15);
      for (let t = WIND_MS; t < SPIN_MS - SETTLE_MS; t += 4) expect(at(t + 4), `${f.n} at ${t}`).toBeGreaterThanOrEqual(at(t) - 1e-9);
      const peak = at(SPIN_MS - SETTLE_MS);
      expect(peak - finalAngle(f)).toBeCloseTo(overshoot(f.n));
      expect(overshoot(f.n)).toBeLessThanOrEqual(3.5);
      for (let t = SPIN_MS - SETTLE_MS; t < SPIN_MS; t += 4) expect(at(t + 4)).toBeLessThanOrEqual(at(t) + 1e-9);
      expect(at(SPIN_MS / 2) - restAngle(f.n)).toBeGreaterThan(360);                   // it really spins
    }
  });

  it('is the same for the same moment: a screen that joins late draws what the others draw', () => {
    const f = { n: 9, index: 4, spunAt: T0 };
    for (const t of [0, 100, 1234, 4000, 4799, 4800, 9000]) expect(wheelAngle({ ...f }, T0 + t)).toBe(wheelAngle(f, T0 + t));
    expect(wheelAngle(f, T0 - 500)).toBe(restAngle(9));
  });

  it('counts the pegs passing the pointer, which pushes the pointer only as one comes up under it', () => {
    const n = 8, seg = 45;
    expect(pegsPassed(restAngle(n), n)).toBe(0);
    expect(pegsPassed(-0.01, n)).toBe(0);
    expect(pegsPassed(0.01, n)).toBe(1);
    expect(pegsPassed(360 + 0.01, n)).toBe(9);
    expect(pointerPush(-seg / 2, n)).toBe(0);                     // mid-slice: free
    expect(pointerPush(-0.2, n)).toBeGreaterThan(10);             // a peg right under the tip
    for (const f of spins()) expect(pointerPush(finalAngle(f), f.n), `${f.n}`).toBe(0);   // at rest the pointer hangs straight
  });

  it('says what the screens show: the spin, the landed wheel for the hold, then the game', () => {
    expect(wheelPhase(T0, T0 + 10)).toBe('spinning');
    expect(wheelPhase(T0, T0 + SPIN_MS)).toBe('landed');
    expect(wheelPhase(T0, T0 + SPIN_MS + WHEEL_HOLD_MS - 1)).toBe('landed');
    expect(wheelPhase(T0, T0 + SPIN_MS + WHEEL_HOLD_MS)).toBe('gone');
    expect(WHEEL_HOLD_MS).toBeGreaterThanOrEqual(1200);
  });
});
