import { describe, expect, it } from 'vitest';
import { bellAndTick, dealTeams, myTeamOf, ringBell, teamIndexOf } from './teams';

const teams = [{ teamId: 'A' as const, members: ['a', 'b'] }, { teamId: 'B' as const, members: ['c'] }];

describe('team helpers', () => {
  it('finds a player\'s team', () => {
    expect(teamIndexOf(teams, 'c')).toBe(1);
    expect(teamIndexOf(teams, 'z')).toBe(-1);
    expect(myTeamOf(teams, 'b')).toBe('A');
    expect(myTeamOf(teams, 'z')).toBeNull();
  });
  it('deals teams, preferring a valid given deal', () => {
    const ctx = { duelists: ['a', 'c'] as [string, string], participants: ['a', 'b', 'c', 'd'], rng: () => 0.3 };
    const dealt = dealTeams(ctx);
    expect(dealt.teams.map((t) => t.captainId)).toEqual(['a', 'c']);
    expect(dealt.teams.flatMap((t) => t.memberIds).sort()).toEqual(['a', 'b', 'c', 'd']);
    const given = { teams: [{ teamId: 'A', captainId: 'a', memberIds: ['a'] }, { teamId: 'B', captainId: 'c', memberIds: ['c', 'b', 'd'] }], policy: 'balanced_random', version: '1' };
    expect(dealTeams(ctx, given)).toBe(given);
    expect(dealTeams(ctx, { teams: [] })).not.toBe(given);
  });
  it('sets the bell and a tick only before it', () => {
    expect(bellAndTick(100, 40)).toEqual([{ id: 'end', at: 100 }, { id: 'tick', at: 40 }]);
    expect(bellAndTick(100, 100)).toEqual([{ id: 'end', at: 100 }]);
    expect(bellAndTick(100, Infinity)).toEqual([{ id: 'end', at: 100 }]);
  });
  it('rings the bell only for the end deadline', () => {
    expect(ringBell({ endsAt: 100 }, 'end', 60).endsAt).toBe(60);
    expect(ringBell({ endsAt: 50 }, 'end', 60).endsAt).toBe(50);
    expect(ringBell({ endsAt: 100 }, 'tick', 60).endsAt).toBe(100);
  });
});
