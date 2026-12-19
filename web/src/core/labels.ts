// Names and badges the console and the TV both show, built once so the two screens cannot drift apart.
// (The per-phase badge strings stay where each screen builds them; only what is meant to match is here.)
import { duelAppInfo } from './duelgame';
import type { DrawOff } from './drawoff';
import { GAMES } from './party';
import type { PartyGame } from './party';

import type { Game } from './types';

/** What the tie will be settled with, for "Starting ...": one of the night's games, picked as it starts (core/tiegame.ts). */
export function tiebreakLabel(_game: Game): string {
  return 'a mini-game';
}

/** What players and hosts call the screen the whole room watches (the code calls it `tv`). One place, so the wording cannot drift. */
export const SCREEN = 'the shared screen';
export const SCREEN_CAP = 'The shared screen';
export const SCREEN_SHORT = 'shared screen';

const labBadge = (label: string) => `🧪 GAME LAB: ${label.toUpperCase()}`;

/** The running party game's emoji and name. */
export function partyInfo(game: Game): { emoji: string; label: string } {
  const mg = game.minigame as PartyGame | undefined;
  return (mg && GAMES[mg.type]) || { emoji: '🎉', label: 'Party game' };
}

/** The badge for a party game in play (or in the Game Lab). */
export function partyBadge(game: Game): string {
  const g = partyInfo(game);
  return game.currentTurn?.lab ? labBadge(g.label) : game.currentTurn?.bonus ? bonusBadge(g.label) : `${g.emoji} ${g.label.toUpperCase()}`;
}
/** A bonus round's badge: what it is first, then the game. */
export const bonusBadge = (label: string) => `⭐ BONUS ROUND: ${label.toUpperCase()}`;

/** The running in-app mini-game's emoji and name. */
export function arenaInfo(game: Game): { emoji: string; label: string } {
  const info = duelAppInfo(game.arenaView?.gameId);
  return { emoji: info?.emoji ?? '🎮', label: info?.label ?? 'Mini-game' };
}

/** The badge for an in-app mini-game in play (or in the Game Lab). */
export function arenaBadge(game: Game): string {
  const g = arenaInfo(game);
  return game.currentTurn?.lab ? labBadge(g.label) : game.currentTurn?.bonus ? bonusBadge(g.label) : `${g.emoji} ${g.label.toUpperCase()}`;
}

/** How many of a Draw Off's duellists have handed in a drawing. */
export function drawOffDone(mg: DrawOff): { done: number; total: number } {
  return { done: Object.keys(mg.submissions || {}).length, total: mg.participants.length };
}
