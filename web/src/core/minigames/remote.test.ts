// Every game is rated for playing apart, under the name players know it by, so a new game cannot slip into
// Setup's remote preset or the Play anywhere guide unrated.
import { describe, expect, it } from 'vitest';
import { duelAppInfo } from '../duelgame';
import { GAMES } from '../party';
import { DEFAULT_DUEL_GAMES } from '../settings';
import { registered } from './registry';
import { MORE_ROOM_GAMES, ON_CAMERA_ROOM_GAMES, REMOTE_GAMES, remoteFitness, ROOM_GAMES, ROOM_IDEA_KINDS, ROOM_IDEAS, roomGameFitness, roomSample } from './remote';
import { ROOM_GAME_HOW, ROOM_GAME_NAME } from '../settings';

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

describe('ideas for more games in the room', () => {
  it('every idea has a type, what you need, how it is won and how it plays on a call, and fits the fields', () => {
    expect(ROOM_IDEAS.length).toBeGreaterThanOrEqual(12);
    const kinds = ROOM_IDEA_KINDS.map((k) => k.kind);
    for (const g of ROOM_IDEAS) {
      expect(kinds, g.name).toContain(g.kind);
      expect(g.need.trim().length, g.name).toBeGreaterThan(3);
      expect(g.how.trim().length, g.name).toBeGreaterThan(8);
      expect(g.how.length, g.name).toBeLessThanOrEqual(ROOM_GAME_HOW);
      expect(g.name.length, g.name).toBeLessThanOrEqual(ROOM_GAME_NAME);
      expect(['fine', 'room'], g.name).toContain(g.remote);
      expect(g.why.trim().length, g.name).toBeGreaterThan(5);
    }
    for (const k of kinds) expect(ROOM_IDEAS.filter((g) => g.kind === k).length, k).toBeGreaterThanOrEqual(2);
  });
  it('none is on unless the host ticks it, no name is used twice, and a ticked one brings its line and its rating', () => {
    const names = [...ROOM_GAMES, ...MORE_ROOM_GAMES, ...ROOM_IDEAS].map((g) => g.name.toLowerCase());
    expect(new Set(names).size).toBe(names.length);
    for (const g of ROOM_IDEAS) expect(DEFAULT_DUEL_GAMES).not.toContain(g.name);
    expect(roomSample('antler ring toss')?.how).toBe('Five rings each at the antlers. Most ringed wins.');
    expect(roomGameFitness('Antler Ring Toss')).toBe('room');
    expect(roomGameFitness('Cup Stack')).toBe('fine');
  });
  it("names no brand or show owned by anyone else", () => {
    for (const g of ROOM_IDEAS) expect(`${g.name} ${g.how} ${g.need}`).not.toMatch(/jenga|minute to win|twister|lego|uno/i);
  });
});
