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

/** What the button under a phone's bid amounts says: what pressing it will send. Nothing is sent before it is
 *  pressed, and it says so plainly (a quip there, "Seal it, no takebacks", left people who had tapped Pass waiting). */
export const confirmBidLabel = (amount: number | null): string =>
  (amount == null ? 'Pick a bid, or Pass' : amount === 0 ? 'Confirm: pass' : `Confirm: bid ${amount}`);

/** "1 gift", "0 gifts", "3 gifts". */
export const countOf = (n: number, word: string): string => `${n} ${word}${n === 1 ? '' : 's'}`;

/** Under a duellist's name before the duel: who they are in it and what they have in the pot. A challenger with nothing
 *  staked (a classic steal, a bid of 0) is not said to have "put chips on the line". */
export function cornerRole(t: { challengerId?: string | null; isYieldDuel?: boolean; bids?: Record<string, { amount?: number }> | null }, pid?: string | null): string {
  const bid = (pid && t.bids?.[pid]?.amount) || 0;
  const challenger = t.isYieldDuel || pid === t.challengerId;
  if (!challenger) return 'Defender · defends for free';
  const paid = t.isYieldDuel ? Math.floor(bid / 2) : bid;
  return paid > 0 ? `Challenger · ${countOf(paid, 'chip')} in the pot` : 'Challenger';
}

/** The Misfit auction, in a line: who may bid and what happens. The active player does not bid. */
export const auctionLine = (active: string): string => `Everyone but ${active} can bid. ${active} duels the top bidder.`;

/** Under the loser's name on the verdict: what the duel cost them. Only a defender defends for free; a challenger who
 *  lost a Gambit, a Reprisal or a steal paid its cost before the duel. */
export const loserNote = (duel: { loserPaid: number; loserChallenged?: true }): string =>
  (duel.loserPaid > 0 ? `paid ${duel.loserPaid}` : duel.loserChallenged ? 'challenged and lost' : 'defended for free');

/** What a moment means, said on the shared screen as it happens (Kevin's picks, 2026-12-21): a first-timer at his
 *  party could see a Reprisal or a Gambit come up and not know what it was. */
export const reprisalWhy = (name: string): string => `${name} lost, and may now pay to pick a fight over a different gift. Or sulk. Both are allowed.`;
export const GAMBIT_WHY = "No bids. Keep the gift, or play the Grump's Gambit: pay up, duel a player, and swap if you win.";
/** A gift goes to the Misfit pile (`gift`: its name with its article, as core/names.ts theGift gives it). */
export const misfitWhy = (gift: string): string => {
  const many = /[^s]s$/i.test(gift.trim());        // "the Fuzzy socks" are taken home; "a candle" is
  return `To the Misfit pile with ${gift}. Unloved for now. Somebody is taking ${many ? 'them' : 'it'} home later, like it or not.`;
};
