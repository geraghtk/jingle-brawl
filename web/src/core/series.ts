// A duel played as a series: at a table bigger than a team game holds, the game is played best of three with a
// new crew each round, so more of the table gets a go (core/duelgame.ts starts each round). This is the score as
// a screen reads it: the rounds won, counting a round that has just ended and not yet been handed on.
import { arenaOf } from './minigames/runtime';
import type { Game, PlayerId } from './types';

export interface SeriesView { round: number; of: number; toWin: number; wins: Record<PlayerId, number>; over: boolean }

export function seriesView(game: Game): SeriesView | null {
  const s = game.currentTurn?.duelSeries;
  if (!s) return null;
  const wins: Record<PlayerId, number> = { ...(s.wins || {}) };
  const a = arenaOf(game);
  const w = a && !a.practice && a.endedAt != null && a.result?.status === 'resolved' ? a.result.duel?.winningDuelistId : undefined;
  if (w) wins[w] = (wins[w] || 0) + 1;
  return { round: s.round, of: s.of, toWin: s.toWin, wins, over: Object.values(wins).some((n) => n >= s.toWin) };
}
