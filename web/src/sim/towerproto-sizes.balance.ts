// Balance by table size: even teams (a team one short always plays with its bot here: `alwaysFill`, so uneven
// teams are never dealt), and the shape of a game (how it ends, how long, how many
// presents are left, what does the hurting). 150 games a size.
import { describe, expect, it } from 'vitest';
import { play, say } from './towerproto-balance';
import type { Played } from './towerproto-balance';

const N = 150;
const EVEN: [number, number][] = [[2, 2], [3, 3], [4, 4]];
const cache = new Map<string, Played>();
const of = (sizes: [number, number]) => { const k = sizes.join(' v '); if (!cache.has(k)) cache.set(k, say(k, play(sizes, N))); return cache.get(k)!; };

describe('even teams', () => {
  it.each(EVEN)('%i v %i: either side wins between 40 and 60 games in 100', (a, b) => {
    const r = of([a, b]);
    expect(r.a).toBeGreaterThanOrEqual(0.4); expect(r.a).toBeLessThanOrEqual(0.6);
  });
  it('over every even size together neither end of the street is the better one: 45 to 55', () => {
    const all = EVEN.flatMap((s) => of(s).all), a = all.filter((g) => g.winner === 'A').length / all.length;
    expect(a).toBeGreaterThanOrEqual(0.45); expect(a).toBeLessThanOrEqual(0.55);
  });
});

describe('the shape of a game', () => {
  const sizes = EVEN;
  it.each(sizes)('%i v %i: every game has a winner (the host is left to decide at most 1 game in 100)', (a, b) => {
    expect(of([a, b]).none).toBeLessThanOrEqual(0.01);
  });
  it.each(sizes)('%i v %i: a game ends with a tree emptied, not at the long stop: 95 in 100 or more, and at most 2 in 100 are called', (a, b) => {
    const r = of([a, b]);
    expect(r.emptied).toBeGreaterThanOrEqual(0.95);
    expect(r.bell + r.sudden + r.calledOff).toBeLessThanOrEqual(0.02);
  });
  it.each(sizes)('%i v %i: a game does not drag: the median is 150 seconds or less', (a, b) => {
    expect(of([a, b]).secs).toBeLessThanOrEqual(150);
  });
  it.each(sizes)('%i v %i: the winners keep some of their presents: a team ends with 1 to 5 of its 10 on average (the losers have none)', (a, b) => {
    for (const left of of([a, b]).presents) { expect(left).toBeGreaterThanOrEqual(1); expect(left).toBeLessThanOrEqual(5); }
  });
  it.each(sizes)('%i v %i: a game is not over too soon: the median is 95 seconds or more', (a, b) => {
    expect(of([a, b]).secs).toBeGreaterThanOrEqual(95);
  });
  it.each(sizes)('%i v %i: presents go from early on and keep going: the first in under 80 s, the sixth at least 10 s later', (a, b) => {
    const r = of([a, b]);
    expect(r.first).toBeLessThanOrEqual(80);
    expect(r.sixth - r.first).toBeGreaterThanOrEqual(10);
  });
  it.each(sizes)('%i v %i: charges are spent both ways, and teammates land Big Ones together at least once a game', (a, b) => {
    const r = of([a, b]);
    for (const n of r.bigs) expect(n).toBeGreaterThanOrEqual(2);
    expect(r.sends[0] + r.sends[1]).toBeGreaterThanOrEqual(0.5);
    expect(r.pairs).toBeGreaterThanOrEqual(1);
  });
});

describe('what does the hurting', () => {
  it.each(EVEN)('%i v %i: snowball and cannon each contribute damage', (a,b) => {
    const h = of([a,b]).hurt;
    expect(h.snowball || 0).toBeGreaterThanOrEqual(0.2);
    expect(h.cannon || 0).toBeGreaterThanOrEqual(0.1);
    expect(h.cannon || 0).toBeLessThanOrEqual(0.45);
  });
  it.each(EVEN)('%i v %i: the elves stop the toys, not the bumps: toys bumping each other do under 20 of every 100 hurt', (a, b) => {
    expect(of([a, b]).hurt.melee || 0).toBeLessThanOrEqual(0.2);
  });

});
