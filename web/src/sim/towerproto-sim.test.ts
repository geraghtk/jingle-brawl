// Elf Snowball Chaos played by simulated hands through the real runtime (towerproto-sim.ts): a game always ends, with a
// result, by the time sudden death is called off, whatever the team sizes; and the same seed plays the same game.
import { describe, expect, it } from 'vitest';
import { endingOf, MATCHES, protoGame, report } from './towerproto-sim';

describe('Elf Snowball Chaos played by bots', () => {
  it.each(MATCHES)('%s always finishes, by the end of sudden death at the latest', (_label, sizes) => {
    for (const seed of [1]) {
      const g = protoGame(sizes, seed);
      expect(g.ended, `${sizes} seed ${seed}: ${g.reason}`).toBe(true);
      expect(g.ms).toBeLessThanOrEqual(330_100);                       // the long stop at 300 s, sudden death 30 s more
      expect(g.waves).toBeGreaterThan(3);
      expect(g.presents.every((n) => n >= 0 && n <= 10)).toBe(true);
      expect(['a tree emptied', 'the bell', 'sudden death', 'called off']).toContain(endingOf(g.reason));
      expect(g.dealt.snowball).toBeGreaterThan(0);
    }
  });
  it('the same seed plays the same game', () => {
    expect(protoGame([2, 2], 5)).toEqual(protoGame([2, 2], 5));
  });

});

it('the report has a row for each team size', () => {
  const text = report(1);
  expect(text).toContain('Elf Snowball Chaos');
  for (const [label] of MATCHES) expect(text.split(`| ${label} |`).length).toBe(2);
});

describe('Elf Snowball Chaos played by bots: the maps', () => {
  it('games are played on different maps, forked ones among them, and each side wins on them about as often', () => {
    const games = Array.from({ length: 60 }, (_, i) => protoGame([3, 3], i + 1));
    const maps = new Set(games.map((g) => g.map));
    expect(maps.size).toBeGreaterThan(5);
    const forked = games.filter((g) => g.map > 0);
    expect(forked.length).toBeGreaterThan(40);
    expect(forked.every((g) => g.ended)).toBe(true);
    const a = forked.filter((g) => g.winner === 'A').length / forked.length;
    expect(a).toBeGreaterThan(0.3); expect(a).toBeLessThan(0.7);
    expect(protoGame([2, 2], 3, { config: { rules: { map: 0 } } }).map).toBe(0);   // a config may name the first map
  });
});
