import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { startCueFor, startsNow } from './startSound';

describe('a mini-game makes its start sound once, at the start', () => {
  it('Mecha Santa and Elf Snowball Chaos get the shared start, as the instructions give way (they used to sound theirs on mount)', () => {
    expect(startCueFor('mecha_santa')).toBe('game.go');
    expect(startCueFor('elf_tower_wars')).toBe('game.go');
    expect(startCueFor('pass_the_gremlin')).toBe('game.go');
    expect(startCueFor('nutcracker_knockout')).toBeNull();          // its bell rings for round 1
  });

  it('a practice round and the real game each start once, never as their instructions appear', () => {
    // the room's lifecycles as one screen sees them: the stage is mounted at the first one
    const seen: [string | undefined, string][] = [
      [undefined, 'briefing'],            // instructions up (the stage is under them): silent
      ['briefing', 'briefing'],           // people pressing Ready
      ['briefing', 'active'],             // the practice starts: GO
      ['active', 'active'],
      ['active', 'completed'],            // practice over
      ['completed', 'briefing'],          // "Now for real" (a new stage): silent
      ['briefing', 'active'],             // the real game: GO
      ['active', 'paused'], ['paused', 'active'],   // a pause is not a start
      ['active', 'completed'],
    ];
    expect(seen.map(([was, now]) => startsNow(was, now))).toEqual([false, false, true, false, false, false, true, false, false, false]);
    // a TV opened while the game is already on does not announce a start it never saw
    expect(startsNow(undefined, 'active')).toBe(false);
  });

  it('no game stage sounds a start of its own on its first render', () => {
    for (const stage of ['MechaStage', 'TowerProtoStage', 'VillageField']) {
      const src = readFileSync(resolve(__dirname, `../host/${stage}.tsx`), 'utf8');
      expect(src, stage).not.toMatch(/play\('go'\)/);
      expect(src, stage).not.toMatch(/onFirst/);
    }
    expect(readFileSync(resolve(__dirname, './useHeard.ts'), 'utf8')).not.toMatch(/onFirst\??:/);
  });
});
