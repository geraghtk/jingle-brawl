import { describe, expect, it } from 'vitest';
import { captainTeams } from './scoring';
import type { ScoredTeam } from './scoring';

const teams: ScoredTeam[] = [
  { teamId: 'A' as const, captainId: 'a1', members: ['a1', 'a2'], credit: { a1: 1.234, a2: 0 } },
  { teamId: 'B' as const, captainId: 'b1', members: ['b1'], credit: { b1: 2 } },
];
const who = { gameId: 'g', instanceId: 'i', mode: 'captain_teams' as const, duelists: ['a1', 'b1'] as [string, string], policyVersion: '3', label: 'X Game' };

describe('captainTeams', () => {
  it('a winning team: its captain wins the duel, its members earn the reward', () => {
    const { result, event } = captainTeams(who, teams, 'B', 'first home', 2, { m: 1 });
    expect(result.status).toBe('resolved');
    expect(result.winners).toEqual(['b1']);
    expect(result.losers).toEqual(['a1', 'a2']);
    expect(result.rewards).toEqual([{ playerId: 'b1', points: 2, reason: 'the winning team' }]);
    expect(result.duel).toEqual({ duelists: ['a1', 'b1'], winningDuelistId: 'b1', losingDuelistId: 'a1', resolutionReason: 'first home' });
    expect(result.scoringPolicyVersion).toBe('captain_team@3');
    expect(result.performance).toEqual([{ playerId: 'a1', contribution: 1.23 }, { playerId: 'a2', contribution: 0 }, { playerId: 'b1', contribution: 2 }]);
    expect(result.metrics).toEqual({ m: 1 });
    expect(event).toBe('X Game: team B (first home)');
  });
  it('no winner: the host breaks the tie, nobody is paid', () => {
    const { result, event } = captainTeams(who, teams, null, 'level', 1, {});
    expect(result.status).toBe('requires_tiebreaker');
    expect(result.winners).toEqual([]);
    expect(result.rewards).toBeUndefined();
    expect(result.duel).toEqual({ duelists: ['a1', 'b1'], resolutionReason: 'level' });
    expect(event).toBe('X Game: level');
  });
});
