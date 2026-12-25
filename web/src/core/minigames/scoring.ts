// Scoring policies: how a game's raw outcome becomes a result. Versioned, so a result says which
// rules made it. Only the two the first games need are built.
import type { PlayerId } from '../types';
import type { GameResult, MatchMode } from './contracts';

export interface ScoringPolicy<Input> {
  id: string;
  version: string;
  result(gameId: string, instanceId: string, mode: MatchMode, input: Input, duelists?: [PlayerId, PlayerId]): GameResult;
}

/** One loser (e.g. holding the Gremlin at doom). A duel's other duelist wins; a free-for-all has survivors, no winner. */
export const singleLoser: ScoringPolicy<{ loser: PlayerId; participants: PlayerId[]; reason: string }> = {
  id: 'single_loser', version: '1',
  result(gameId, instanceId, mode, { loser, participants, reason }, duelists) {
    const survivors = participants.filter((p) => p !== loser);
    const base = { gameId, instanceId, mode, losers: [loser], scoringPolicyVersion: 'single_loser@1', reason, metrics: { survivors } };
    if (duelists && duelists.includes(loser)) {
      const winner = duelists[0] === loser ? duelists[1] : duelists[0];
      return { ...base, status: 'resolved', winners: [winner], duel: { duelists, winningDuelistId: winner, losingDuelistId: loser, resolutionReason: reason } };
    }
    if (duelists) return { ...base, status: 'requires_tiebreaker', winners: [], duel: { duelists, resolutionReason: 'a bystander lost; the duelists are still level' } };
    return { ...base, status: 'resolved', winners: [] };     // free-for-all: no invented champion
  },
};

/** Party points by place for the players who are not duelling (they play for the fun of it): the best
 *  score gets `ladder[0]`, the next `ladder[1]`, ...; level scores share a place; no score, no points. */
export function placeRewards(scores: Record<PlayerId, number>, ids: PlayerId[], ladder: number[], reason: string) {
  const scored = ids.filter((p) => (scores[p] || 0) > 0);
  return scored.map((playerId) => ({ playerId, points: ladder[scored.filter((q) => scores[q] > scores[playerId]).length] || 0, reason }))
    .filter((r) => r.points > 0);
}

/** Two scores head to head: the higher wins; equal is a tie the caller must break. */
export const headToHead: ScoringPolicy<{ scores: Record<PlayerId, number>; reason: string }> = {
  id: 'head_to_head', version: '1',
  result(gameId, instanceId, mode, { scores, reason }, duelists) {
    if (!duelists) throw new Error('head_to_head needs two duelists');
    const [a, b] = duelists;
    const base = { gameId, instanceId, mode, scoringPolicyVersion: 'head_to_head@1', reason, performance: duelists.map((p) => ({ playerId: p, score: scores[p] || 0 })) };
    if ((scores[a] || 0) === (scores[b] || 0)) return { ...base, status: 'requires_tiebreaker', winners: [], losers: [], duel: { duelists, resolutionReason: 'a tie' } };
    const [w, l] = (scores[a] || 0) > (scores[b] || 0) ? [a, b] : [b, a];
    return { ...base, status: 'resolved', winners: [w], losers: [l], duel: { duelists, winningDuelistId: w, losingDuelistId: l, resolutionReason: reason } };
  },
};

/** The part of a team a captain-teams result needs. */
export interface ScoredTeam { teamId: 'A' | 'B'; captainId: PlayerId; members: PlayerId[]; credit: Record<PlayerId, number> }

/** The end of a captain-teams game (two teams, each under a captain duelling for the other's gift): the
 *  winning team's captain wins the duel and its members earn `rewardBase` Party points; no winner is a tie the
 *  host must break. `label` heads the log line ("🎁 Some Assembly Required"); `metrics` is the game's own. The caller
 *  adds anything else to its events (the conveyor's earlier ones) and clears its own state. */
export function captainTeams(
  a: { gameId: string; instanceId: string; mode: MatchMode; duelists: [PlayerId, PlayerId]; policyVersion: string; label: string },
  teams: ScoredTeam[], winner: 'A' | 'B' | null, reason: string, rewardBase: number, metrics: Record<string, unknown>,
): { result: GameResult; event: string } {
  const performance = teams.flatMap((t) => t.members.map((playerId) => ({ playerId, contribution: Math.round((t.credit[playerId] || 0) * 100) / 100 })));
  const base = { gameId: a.gameId, instanceId: a.instanceId, mode: a.mode, performance, metrics, scoringPolicyVersion: `captain_team@${a.policyVersion}`, reason };
  const duelists = a.duelists;
  if (!winner) return { result: { ...base, status: 'requires_tiebreaker', winners: [], losers: [], duel: { duelists, resolutionReason: reason } }, event: `${a.label}: ${reason}` };
  const win = teams.find((t) => t.teamId === winner)!, lose = teams.find((t) => t.teamId !== winner)!;
  const result: GameResult = {
    ...base, status: 'resolved', winners: win.members, losers: lose.members,
    rewards: win.members.map((playerId) => ({ playerId, points: rewardBase, reason: 'the winning team' })),
    duel: { duelists, winningDuelistId: win.captainId, losingDuelistId: lose.captainId, resolutionReason: reason },
  };
  return { result, event: `${a.label}: team ${win.teamId} (${reason})` };
}
