// Balance by map: on each of the nine village maps, three a side, neither end of the street is the better one,
// and the forked maps play like the first. 60 games a map.
import { describe, expect, it } from 'vitest';
import { MAP_COUNT } from '../core/minigames/towerproto/view';
import { play, say } from './towerproto-balance';
import type { Played } from './towerproto-balance';

const N = 60;
const MAPS = Array.from({ length: MAP_COUNT }, (_, i) => i);
const cache = new Map<number, Played>();
const on = (map: number) => { if (!cache.has(map)) cache.set(map, say(`map ${map}, 3 v 3`, play([3, 3], N, { map, from: 1000 }))); return cache.get(map)!; };

describe('every map', () => {
  it('there are nine, and each game here was played on the one it asked for', () => {
    expect(MAPS).toHaveLength(9);
    for (const m of MAPS) expect(on(m).all.every((g) => g.map === m), `map ${m}`).toBe(true);
  });
  it.each(MAPS)('map %i: either side wins between 30 and 70 games in 100', (m) => {
    const r = on(m);
    expect(r.a).toBeGreaterThanOrEqual(0.3); expect(r.a).toBeLessThanOrEqual(0.7);
  });
  it.each(MAPS)('map %i: every game has a winner, and the winners keep some presents (1 to 5 left a team on average, the losers having none)', (m) => {
    const r = on(m);
    expect(r.none).toBeLessThanOrEqual(0.02);
    for (const left of r.presents) { expect(left).toBeGreaterThanOrEqual(1); expect(left).toBeLessThanOrEqual(5); }
  });
  it('over all nine together the two ends are level: 45 to 55', () => {
    const all = MAPS.flatMap((m) => on(m).all), a = all.filter((g) => g.winner === 'A').length / all.length;
    expect(a).toBeGreaterThanOrEqual(0.45); expect(a).toBeLessThanOrEqual(0.55);
  });
  it('a fork does not change how hard the game is: on the forked maps a team is left with within one present of what it has on the first map', () => {
    const first = (on(0).presents[0] + on(0).presents[1]) / 2;
    for (const m of MAPS.slice(1)) expect(Math.abs((on(m).presents[0] + on(m).presents[1]) / 2 - first), `map ${m}`).toBeLessThanOrEqual(1);
  });
  it('nor how it ends: a tree is emptied on the forked maps within 20 games in 100 of how often it is on the first', () => {
    for (const m of MAPS.slice(1)) expect(Math.abs(on(m).emptied - on(0).emptied), `map ${m}`).toBeLessThanOrEqual(0.2);
  });
});
