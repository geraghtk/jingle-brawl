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
