import { describe, expect, it } from 'vitest';
import { dispatch } from '../intents';
import { rng } from '../rng';
import { apply, NOW, table } from '../testkit';
import { labGames, practiceSeats } from './lab';
import type { Game } from '../types';

function room(): Game {
  const g = table(4);
  for (const id of ['p2', 'p3', 'p4']) g.players![id]!.isBot = true;
  return { ...g, phase: 'lobby', settings: { practiceOnly: true, readyCheck: false } };
}
const start = (g: Game, id: string, who = 'p1') => dispatch(g, who, { type: 'practice_start', gameId: id }, { now: NOW, rng: rng(12) });

describe('public practice', () => {
  it.each(labGames().map(g => g.id))('starts %s with the human in the match and enough bots', id => {
    const before = room();
    const plan = start(before, id);
    expect(plan.error).toBeUndefined();
    const after = apply(before, plan);
    expect(after.currentTurn?.lab?.players[0]).toBe('p1');
    expect(after.currentTurn?.lab?.players.length).toBe(practiceSeats(id));
    expect(after.players).toEqual(before.players);
    expect(after.phase).toBe('lobby');
    expect(start(after, id).error).toBeTruthy();
  });

  it('reserves the practice button for the paired person and supported games', () => {
    const g = room();
    expect(start(g, 'draw_off').error).toBeTruthy();
    expect(start(g, 'nutcracker_knockout', 'p2').error).toBeTruthy();
    expect(start({ ...g, settings: {} }, 'nutcracker_knockout').error).toBeTruthy();
  });
});
