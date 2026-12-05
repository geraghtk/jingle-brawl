// The two Elf Tower Wars prototypes played by simulated hands through the real runtime (towerproto-sim.ts): a game
// always ends, with a result, by the time sudden death is called off, whatever the team sizes; and the same seed
// plays the same game.
import { describe, expect, it } from 'vitest';
import { endingOf, MATCHES, protoGame, report } from './towerproto-sim';
import type { ProtoId } from './towerproto-sim';

const IDS: ProtoId[] = ['tower_race', 'tower_clash'];

describe.each(IDS)('%s played by bots', (id) => {
  it.each(MATCHES)('%s always finishes, by the end of sudden death at the latest', (_label, sizes) => {
    for (const seed of [1]) {
      const g = protoGame(id, sizes, seed);
      expect(g.ended, `${id} ${sizes} seed ${seed}: ${g.reason}`).toBe(true);
      expect(g.ms).toBeLessThanOrEqual(120_100);                       // the bell at 90 s, sudden death 30 s more
      expect(g.waves).toBeGreaterThan(3);
      expect(g.presents.every((n) => n >= 0 && n <= 10)).toBe(true);
      expect(['a tree emptied', 'the bell', 'sudden death', 'called off']).toContain(endingOf(g.reason));
      expect(g.levels[0] + g.levels[1]).toBeGreaterThan(0);            // the hands do spend their coins
    }
  });
  it('the same seed plays the same game', () => {
    expect(protoGame(id, [2, 2], 5)).toEqual(protoGame(id, [2, 2], 5));
  });
  it('a team that only buys toys and one that only levels up both play to an end', () => {
    const g = protoGame(id, [2, 2], 3, { lean: ['send', 'level'] });
    expect(g.ended).toBe(true);
    expect(g.levels[0]).toBe(0);
    expect(g.sends[1]).toBe(0);
    expect(g.sends[0]).toBeGreaterThan(0);
  });
});

it('the report has a row for each team size of both prototypes', () => {
  const text = report(1);
  for (const id of IDS) expect(text).toContain(id);
  for (const [label] of MATCHES) expect(text.split(`| ${label} |`).length).toBe(3);
});

describe('tower_clash played by bots: the maps', () => {
  it('games are played on different maps, forked ones among them, and each side wins on them about as often', () => {
    const games = Array.from({ length: 60 }, (_, i) => protoGame('tower_clash', [3, 3], i + 1));
    const maps = new Set(games.map((g) => g.map));
    expect(maps.size).toBeGreaterThan(5);
    const forked = games.filter((g) => g.map > 0);
    expect(forked.length).toBeGreaterThan(40);
    expect(forked.every((g) => g.ended)).toBe(true);
    const a = forked.filter((g) => g.winner === 'A').length / forked.length;
    expect(a).toBeGreaterThan(0.3); expect(a).toBeLessThan(0.7);
    expect(protoGame('tower_race', [2, 2], 3).map).toBe(0);
  });
});
