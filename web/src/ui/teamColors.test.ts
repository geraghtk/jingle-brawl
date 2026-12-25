import { describe, expect, it } from 'vitest';
import { SIDE_COLORS, teamColor } from './teamColors';
import { TEAM_COLORS } from './conveyor';
import { MECHA_COLORS } from './mecha/look';
import { ROBOT_COLORS } from './robots/look';
import { TEAM_NAMES } from '../core/minigames/towerproto/view';
import { toyArt } from './villageArt';

describe('team colours', () => {
  it('one pair for every game', () => {
    expect(teamColor(0)).toBe(SIDE_COLORS[0]);
    expect(teamColor('B')).toBe(SIDE_COLORS[1]);
    expect(TEAM_COLORS).toEqual({ A: SIDE_COLORS[0], B: SIDE_COLORS[1] });
    for (const c of [MECHA_COLORS, ROBOT_COLORS]) expect([...c]).toEqual([...SIDE_COLORS]);
  });
  it('Elf Snowball Chaos (drawn in SIDE_COLORS) names and paints its teams in the same order: side 0 red, side 1 green', () => {
    expect(SIDE_COLORS).toEqual(['#ff3366', '#18b88a']);                   // (red, then green)
    expect(TEAM_NAMES).toEqual(['Red elves', 'Green elves']);
    expect(toyArt('soldier', 0).src).toMatch(/-red\.webp$/);
    expect(toyArt('soldier', 1).src).toMatch(/-green\.webp$/);
  });
});
