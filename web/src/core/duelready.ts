// A duel starts when its two duelists say they are ready, not when the host presses a button (Kevin, 2026-11-27:
// "starting a duel ... should be triggered by player readiness"). Each duelist's phone shows "Ready", the room starts
// the duel the moment both have pressed it (a bot is always ready, a phone that has dropped is not waited for), and
// the host's Start button stays on the console as an override. This file says which duel is waiting and how it
// starts; `table.ts` offers the button, `hostauto.ts` starts it.
import * as A from './actions';
import { auctionDuel } from './duel';
import type { Rng } from './rng';
import { rankedBids } from './rules';
import { refuse, Tx } from './tx';
import type { Game, Plan, PlayerId } from './types';

/** A beat after the last Ready, so every screen shows both duelists ready before the duel takes over. */
export const DUEL_GO_MS = 1200;

export interface PendingDuel {
  duelists: [PlayerId, PlayerId];
  start: (game: Game, ctx: { now: number; rng: Rng }) => Plan;
}

/** The duel this turn is waiting to start, if any: one bid at the reveal, a fight, a yield duel, the Misfit auction's duel. */
export function pendingDuel(game: Game): PendingDuel | null {
  const t = game.currentTurn;
  if (!t) return null;
  const bids = () => rankedBids(t);
  if (t.phase === 'reveal' && t.openerId) {
    const b = bids();
    if (b.length !== 1) return null;
    const c = b[0][0], d = t.openerId;
    return { duelists: [c, d], start: (g) => A.startDuel(g, c, d) };
  }
  if (t.phase === 'duel_pending' && t.challengerId && t.openerId) {
    const c = t.challengerId, d = t.openerId;
    return { duelists: [c, d], start: (g) => A.startDuel(g, c, d) };
  }
  if (t.phase === 'yield_pending' && t.yieldC1 && t.yieldC2) {
    const a = t.yieldC1, b = t.yieldC2;
    return { duelists: [a, b], start: (g, ctx) => A.startYieldDuel(g, a, b, false, ctx) };
  }
  if (t.phase === 'endgame_reveal' && t.activePlayerId) {
    const b = rankedBids(t);
    if (!b.length) return null;
    const bidder = b[0][0], active = t.activePlayerId;
    return { duelists: [bidder, active], start: (g) => auctionDuel(g, bidder) };
  }
  return null;
}

const readyOf = (game: Game): Record<PlayerId, boolean> => game.currentTurn?.duelReady || {};

/** The duelists the room still waits for: not ready yet, not a bot, their phone still here. */
export function awaitedDuelists(game: Game, pd = pendingDuel(game)): PlayerId[] {
  if (!pd) return [];
  const ready = readyOf(game);
  return pd.duelists.filter((id) => !ready[id] && !game.players?.[id]?.isBot && game.players?.[id]?.connected !== false);
}

/** Is `me` one of the duelists of the duel waiting to start, and not ready yet? */
export const mayReady = (game: Game, me: PlayerId): boolean => {
  const pd = pendingDuel(game);
  return !!pd && pd.duelists.includes(me) && !readyOf(game)[me];
};

/** A duelist says they are ready. */
export function duelReady(game: Game, me: PlayerId, now: number): Plan {
  if (!mayReady(game, me)) return refuse('Nothing to be ready for');
  return new Tx(game).set(`currentTurn/duelReady/${me}`, true).set('currentTurn/duelReadyAt', now).plan();
}

/** When the room may start the waiting duel (null: someone is still to say ready). */
export function duelGoAt(game: Game): number | null {
  const pd = pendingDuel(game);
  if (!pd || awaitedDuelists(game, pd).length) return null;
  const at = game.currentTurn?.duelReadyAt;
  return typeof at === 'number' ? at + DUEL_GO_MS : 0;
}
