import { describe, expect, it } from 'vitest';
import { tableGames } from './duelgame';
import { aboutLength } from './lengths';
import { remoteFitness } from './minigames/remote';

describe('how long a game on phones lasts', () => {
  it('every game Setup offers has a length to say', () => {
    for (const a of [...tableGames('all', 99), 'draw_off']) {
      expect(aboutLength(a), a).toMatch(/^(Under a minute|About \d minutes?)$/);
      expect(remoteFitness(a), a).toBeTruthy();
    }
    expect(aboutLength('whack_elf')).toBe('Under a minute');
    expect(aboutLength('reindeer_ring_toss')).toBe('About 1 minute');
    expect(aboutLength('elf_tower_wars')).toBe('About 2 minutes');
    expect(aboutLength('no_such_game')).toBe('');
  });
});
