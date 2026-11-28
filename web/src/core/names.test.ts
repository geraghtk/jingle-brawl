import { describe, expect, it } from 'vitest';
import { chipWord, nameList, nameOf } from './names';
import type { Game } from './types';

const game = { players: { p1: { name: 'Alice' }, p2: { name: '' } } } as unknown as Game;

describe('nameOf', () => {
  it('gives the name, or the fallback', () => {
    expect(nameOf(game, 'p1')).toBe('Alice');
    expect(nameOf(game, 'p1', 'Unknown')).toBe('Alice');
    expect(nameOf(game, 'nobody')).toBe('Someone');
    expect(nameOf(game, 'nobody', '?')).toBe('?');
    expect(nameOf(game, null, 'Unknown')).toBe('Unknown');
    expect(nameOf(game, undefined)).toBe('Someone');
    expect(nameOf(game, 'p2', '')).toBe('');
    expect(nameOf(game, 'p2', 'Player')).toBe('Player');
  });
});

describe('chipWord', () => {
  it('reads one chip as singular and the rest as plural', () => {
    expect(chipWord(0)).toBe('0 chips');
    expect(chipWord(1)).toBe('1 chip');
    expect(chipWord(2)).toBe('2 chips');
  });
});

describe('nameList', () => {
  it('joins names in words', () => {
    expect(nameList([])).toBe('');
    expect(nameList(['A'])).toBe('A');
    expect(nameList(['A', 'B'])).toBe('A and B');
    expect(nameList(['A', 'B', 'C'])).toBe('A, B and C');
  });
});
