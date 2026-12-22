// Ring Toss's effects as sums (ui/ringtoss/fx.ts): what a frame of each is made of, and that it is the same on every screen.
import { describe, expect, it } from 'vitest';
import { bezier, BURST_MS, burstAt, CONFETTI_MS, confettiAt, easeOut, flakeAt, flakes, papers, PUFF_MS, puffAt, shards, W, flightAt, TRAIL } from './fx';

describe('the curves', () => {
  it('a timing curve starts at nothing, ends at all of it, and never goes back', () => {
    for (const f of [easeOut, bezier(0.12, 0.8, 0.3, 1), bezier(0.4, 0, 0.7, 0.4)]) {
      expect(f(0)).toBe(0);
      expect(f(1)).toBe(1);
      let last = 0;
      for (let x = 0.05; x < 1; x += 0.05) { const y = f(x); expect(y).toBeGreaterThanOrEqual(last - 1e-6); last = y; }
    }
    expect(easeOut(0.5)).toBeGreaterThan(0.5);                       // quick, then slowing
  });
});

describe('the snow', () => {
  it('is the same 38 flakes on every screen, and each falls the height of the scene and comes round again', () => {
    expect(flakes()).toEqual(flakes());
    expect(flakes()).toHaveLength(38);
    const f = flakes()[0];
    const a = flakeAt(f, 3), again = flakeAt(f, 3 + f.dur);
    expect(a.kind).toBe('dot');
    expect(again.y).toBeCloseTo(a.y, 3);
    expect(again.x).toBeCloseTo(a.x, 3);
    for (let t = 0; t < 30; t += 0.7) { const m = flakeAt(f, t); expect(m.y).toBeGreaterThanOrEqual(-12); expect(m.y).toBeLessThanOrEqual(648); }
  });
});

describe('a ringer', () => {
  const at = { sx: 500, sy: 200, k: 1 };
  it('flashes, throws twelve stars outward in its thrower\'s colour, twinkles, and is gone when its time is up', () => {
    const early = burstAt(at, '#ff3366', 100);
    expect(early.filter((m) => m.kind === 'glow')).toHaveLength(1);
    expect(early.filter((m) => m.kind === 'poly' && m.fill === '#ff3366')).toHaveLength(12);
    const mid = burstAt(at, '#ff3366', 600);
    expect(mid.filter((m) => m.kind === 'glow')).toHaveLength(0);                   // the flash is over
    const far = (ms: number) => Math.max(...burstAt(at, '#ff3366', ms).filter((m) => m.kind === 'poly' && m.fill === '#ff3366').map((m) => Math.hypot(m.x - at.sx, m.y - at.sy)));
    expect(far(600)).toBeGreaterThan(far(100));                                     // they have flown outward
    expect(mid.some((m) => m.kind === 'poly' && m.fill === '#ffe27a')).toBe(true);  // a gold twinkle
    expect(burstAt(at, '#ff3366', BURST_MS).filter((m) => m.alpha > 0.01)).toEqual([]);
  });
});

describe('a miss', () => {
  it('breaks the same way on every screen, into 4 to 6 chunks and a few splinters; dust first, then the pieces fly and fall', () => {
    const bits = shards(640, 520, 40, '#18b88a');
    expect(shards(640, 520, 40, '#18b88a')).toEqual(bits);
    expect(shards(300, 500, 40, '#18b88a')).not.toEqual(bits);                      // another ring breaks its own way
    expect(bits.length).toBeGreaterThanOrEqual(8);
    expect(bits.length).toBeLessThanOrEqual(13);
    const soon = puffAt(640, 520, 40, bits, 150);
    expect(soon.every((m) => m.kind === 'glow')).toBe(true);                        // the ring is still bouncing: only dust
    const later = puffAt(640, 520, 40, bits, 700);
    expect(later.filter((m) => m.kind === 'poly').length).toBeGreaterThan(4);
    expect(puffAt(640, 520, 40, bits, PUFF_MS)).toEqual([]);
  });
});

describe('a full set', () => {
  it('46 papers in the ring colours fall the height of the scene, and are gone', () => {
    const lot = papers(7);
    expect(lot).toHaveLength(46);
    expect(lot.every((c) => c.x >= 0 && c.x <= W)).toBe(true);
    const start = confettiAt(lot, 400), end = confettiAt(lot, 1400);
    const mean = (ms: { y: number }[]) => ms.reduce((a, m) => a + m.y, 0) / ms.length;
    expect(mean(end as { y: number }[])).toBeGreaterThan(mean(start as { y: number }[]));
    expect(confettiAt(lot, CONFETTI_MS)).toEqual([]);
  });
});

describe('a ring in the air', () => {
  const ring = { n: 3, x: 0.2, z: 1.2, ms: 900, angle: 0.1, pegId: null };
  const end = { x: 0.2, z: 1.2, h: 0 };
  it('in front of the reindeer: its trail, its shadow on the snow, then the ring in its thrower\'s colour, climbing and coming down', () => {
    const mid = flightAt(ring, 350, end, '#ff3366');
    expect(mid.behind).toBe(false);
    expect(mid.marks.map((m) => m.kind)).toEqual([...TRAIL.map(() => 'ring'), 'oval', 'ring']);
    expect(mid.marks.at(-1)).toMatchObject({ kind: 'ring', color: '#ff3366', alpha: 1 });
    const ys = [50, 200, 350, 500, 650, 800].map((ms) => flightAt(ring, ms, end, '#ff3366').y);
    expect(Math.min(...ys)).toBeLessThan(ys[0]);                              // it goes up the screen (away, and into the air)
    expect(new Set(ys.map(Math.round)).size).toBe(ys.length);                 // and is somewhere new every time
  });
  it('past the reindeer it is behind it: the ring alone, no trail and no shadow, for the layer under the reindeer', () => {
    const long = { ...ring, z: 2.2 }, far = flightAt(long, 880, { x: 0.2, z: 2.2, h: 0 }, '#18b88a');
    expect(far.behind).toBe(true);
    expect(far.marks).toHaveLength(1);
    expect(far.marks[0]).toMatchObject({ kind: 'ring', color: '#18b88a' });
  });
  it('before it has left the hand there is no trail yet', () => {
    expect(flightAt(ring, 10, end, '#ff3366').marks.filter((m) => m.kind === 'ring' && 'flat' in m && m.flat)).toHaveLength(0);
  });
});
