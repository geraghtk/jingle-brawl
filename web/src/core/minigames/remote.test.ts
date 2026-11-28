// Every game is rated for playing apart, under the name players know it by, so a new game cannot slip into
// Setup's remote preset or the Play anywhere guide unrated.
import { describe, expect, it } from 'vitest';
import { duelAppInfo } from '../duelgame';
import { GAMES } from '../party';
import { DEFAULT_DUEL_GAMES } from '../settings';
import { registered } from './registry';
import { ON_CAMERA_ROOM_GAMES, REMOTE_GAMES, remoteFitness, roomGameFitness } from './remote';

describe('fitness for remote play', () => {
  it('rates every in-app game, and only those', () => {
    const ids = [...registered().map((d) => d.id), ...Object.keys(GAMES), 'draw_off'];
    expect(REMOTE_GAMES.map((g) => g.id).sort()).toEqual([...ids].sort());
    for (const id of ids) expect(remoteFitness(id), id).toBeDefined();
    expect(remoteFitness('no_such_game')).toBeUndefined();
  });

  it('names each game as the game does', () => {
    for (const g of REMOTE_GAMES) expect(g.label, g.id).toBe(duelAppInfo(g.id)!.label);
  });

  it('rates every default room duel, by name in any case', () => {
    for (const name of DEFAULT_DUEL_GAMES) expect(roomGameFitness(name), name).toBeDefined();
    expect(roomGameFitness('  thumb war ')).toBe('room');
    expect(roomGameFitness('Charades')).toBeUndefined();
    expect(ON_CAMERA_ROOM_GAMES).toEqual(['Rock, Paper, Scissors', 'Staring Contest', 'Odds & Evens', 'Rhyme Battle']);
  });

  it('keeps the games you play by watching the shared screen out of a shared call', () => {
    for (const id of ['nutcracker_knockout', 'mecha_santa', 'elf_tower_wars']) expect(remoteFitness(id), id).toBe('own-screen');
    for (const id of ['pass_the_gremlin', 'whack_elf', 'sketch_off', 'draw_off']) expect(remoteFitness(id), id).toBe('fine');
  });
});
