import { describe, expect, it } from 'vitest';
import { SIDE_COLORS, teamColor } from './teamColors';
import { TEAM_COLORS } from './conveyor';
import { MECHA_COLORS } from './mecha/look';
import { ROBOT_COLORS } from './robots/look';
import { TOWER_COLORS } from '../ui/towers/art';

describe('team colours', () => {
  it('one pair for every game', () => {
    expect(teamColor(0)).toBe(SIDE_COLORS[0]);
    expect(teamColor('B')).toBe(SIDE_COLORS[1]);
    expect(TEAM_COLORS).toEqual({ A: SIDE_COLORS[0], B: SIDE_COLORS[1] });
    for (const c of [MECHA_COLORS, ROBOT_COLORS, TOWER_COLORS]) expect([...c]).toEqual([...SIDE_COLORS]);
  });
});
