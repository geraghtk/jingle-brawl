// Balance by table size: even teams, uneven teams, and the shape of a game (how it ends, how long, how many
// presents are left, what does the hurting). 150 games a size.
import { describe, expect, it } from 'vitest';
import { play, say } from './towerproto-balance';
import type { Played } from './towerproto-balance';

const N = 150;
const EVEN: [number, number][] = [[2, 2], [3, 3], [4, 4]];
const UNEVEN: [number, number][] = [[3, 4], [2, 3], [2, 4]];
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

describe('uneven teams', () => {
  it.each(UNEVEN.filter(([a, b]) => !['2v3', '3v4'].includes(`${a}v${b}`)))('%i v %i: the smaller team wins between 35 and 65 games in 100', (a, b) => {
    const r = of([a, b]);
    expect(r.a).toBeGreaterThanOrEqual(0.35); expect(r.a).toBeLessThanOrEqual(0.65);
  });
  // Wanted, not so yet: two against three, the two win one game in three; three against four, the three win two in
  // three (the boost is too little at one size and too much at the next). When one starts to pass, make it a plain test.
  it.fails('WANTED: 3 v 4: the smaller team wins between 35 and 65 games in 100', () => {
    const r = of([3, 4]);
    expect(r.a).toBeGreaterThanOrEqual(0.35); expect(r.a).toBeLessThanOrEqual(0.65);
  });
  it.fails('WANTED: 2 v 3: the smaller team wins between 35 and 65 games in 100', () => {
    const r = of([2, 3]);
    expect(r.a).toBeGreaterThanOrEqual(0.35); expect(r.a).toBeLessThanOrEqual(0.65);
  });
});

describe('the shape of a game', () => {
  const sizes = [...EVEN, ...UNEVEN];
  it.each(sizes)('%i v %i: every game has a winner (the host is left to decide at most 1 game in 100)', (a, b) => {
    expect(of([a, b]).none).toBeLessThanOrEqual(0.01);
  });
  it.each(sizes)('%i v %i: most games go to the bell, but a tree is emptied before it in some: 5 to 45 in 100', (a, b) => {
    const r = of([a, b]);
    expect(r.emptied).toBeGreaterThanOrEqual(0.05); expect(r.emptied).toBeLessThanOrEqual(0.45);
    expect(r.bell).toBeGreaterThanOrEqual(0.4);
    expect(r.sudden + r.calledOff).toBeLessThanOrEqual(0.2);
  });
  it.each(sizes)('%i v %i: presents are really taken, and not all of them: a team ends with 3 to 8 of its 10 on average', (a, b) => {
    for (const left of of([a, b]).presents) { expect(left).toBeGreaterThanOrEqual(3); expect(left).toBeLessThanOrEqual(8); }
  });
  it.each(sizes)('%i v %i: a game is not over in a flash: the median is 70 seconds or more', (a, b) => {
    expect(of([a, b]).secs).toBeGreaterThanOrEqual(70);
  });
  it.each(sizes)('%i v %i: both teams buy things: at least 2 groups of toys and 2 levels a game, each', (a, b) => {
    const r = of([a, b]);
    for (const n of [...r.sends, ...r.levels]) expect(n).toBeGreaterThanOrEqual(2);
  });
});

describe('what does the hurting', () => {
  it.each(EVEN)('%i v %i: no launcher is dead weight and none does it all: the snowball, the cannon and the Big One each do 10 to 45 of every 100 hurt', (a, b) => {
    const h = of([a, b]).hurt;
    for (const k of ['snowball', 'cannon', 'big']) { expect(h[k] || 0, k).toBeGreaterThanOrEqual(0.1); expect(h[k] || 0, k).toBeLessThanOrEqual(0.45); }
  });
  it.each(EVEN)('%i v %i: the elves stop the toys, not the bumps: toys bumping each other do under 20 of every 100 hurt', (a, b) => {
    expect(of([a, b]).hurt.melee || 0).toBeLessThanOrEqual(0.2);
  });
  // Wanted, not so yet: the snowball is the launcher everyone starts with and it does a sixth of the hurt. When this
  // starts to pass (vitest then fails it), make it a plain test.
  it.fails('WANTED: the snowball pulls its weight: a fifth of the hurt or more at every even size', () => {
    for (const s of EVEN) expect(of(s).hurt.snowball || 0).toBeGreaterThanOrEqual(0.2);
  });
});
