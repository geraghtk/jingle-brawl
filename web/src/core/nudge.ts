// Is the game waiting on the host? When the host is playing too, their phone shows their own game,
// with the console in a tab next to it; this lights a dot on that tab. Only the moves that move
// the game on count (not overrides, skips or the Peek), and Reveal only once every bid is in.
import { config } from './settings';
import { HOST, offers } from './table';
import type { Game } from './types';

// Since 2026-11-27 the room reveals the bids, starts a duel on its duelists' Ready, spins the wheel, starts an in-app
// duel game, begins the Misfit Lottery and (settings.autoDraw) draws the next name and ends the night by itself: none
// of those is the host's move any more, so none lights the dot. What is left: Start, a room duel's winner, the Draw Off.
const MOVES = new Set(['start', 'duel_winner', 'complete_drawoff']);

export function hostsMove(game: Game, now: number): boolean {
  const mine = offers(game, HOST, now);
  if (mine.some((o) => MOVES.has(o.type))) return true;
  return !config(game.settings).autoDraw && mine.some((o) => o.type === 'draw');
}
