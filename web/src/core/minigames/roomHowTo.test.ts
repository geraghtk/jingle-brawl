// Every room game Setup offers has a card that says how to play it, short enough to read at a glance.
import { describe, expect, it } from 'vitest';
import { OFFERED_ROOM_GAMES, ROOM_HOW_TO } from './roomHowTo';

describe('how to play the room games', () => {
  it('every game Setup offers has a card, and there is no card for a game it does not offer', () => {
    expect(Object.keys(ROOM_HOW_TO).sort()).toEqual([...OFFERED_ROOM_GAMES].sort());
  });
  it.each(Object.entries(ROOM_HOW_TO))('%s: two to four short steps and how it is won, in plain sentences', (_name, card) => {
    expect(card.steps.length).toBeGreaterThanOrEqual(2);
    expect(card.steps.length).toBeLessThanOrEqual(4);
    for (const line of [...card.steps, card.won]) {
      expect(line.length, line).toBeLessThanOrEqual(110);
      expect(line, line).toMatch(/[.?!]$/);
      expect(line, line).not.toMatch(/—|\bTV\b/);
    }
  });
});
