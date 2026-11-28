// Facts about the turn that every screen and the rules used to work out for themselves: whose gift it is,
// what the gift is called, who has sealed a bid, and what comes between two turns. Read-only: nothing here
// builds a plan. (What the opened bids mean is core/reveal.ts.)
import { giftless, misfitPile, wrappedGifts } from './rules';
import type { Game, GiftId, PlayerId, Turn } from './types';

type MaybeTurn = Turn | null | undefined;

/** A Misfit Lottery turn (its auction is `endgame_bidding` / `endgame_reveal`). */
const lottery = (t: Turn) => t.phase.startsWith('endgame_');

/** Whose gift is on the table, so who does not bid: the opener in the main game, the active player in a
 *  Misfit auction. (A main-game turn carries both ids, the same person; a Lottery turn only the active player.) */
export function sitterOf(t: MaybeTurn): PlayerId | undefined {
  if (!t) return undefined;
  return (lottery(t) ? t.activePlayerId : t.openerId ?? t.activePlayerId) || undefined;
}

/** A gift nobody has named, where its name stands by itself (a title, a tile). In the middle of a sentence
 *  a screen says "the gift": `named ? theGift(named) : 'the gift'`. */
export const MYSTERY_GIFT = 'Mystery gift';

export interface TableGift {
  /** The gift's id (the opened gift, or the Misfit up for grabs); none while it is being named. */
  id?: GiftId;
  /** Always something to print: the gift's name, or MYSTERY_GIFT. */
  name: string;
  /** The name only if it has one (to leave a sentence out, or to say "the gift" instead). */
  named?: string;
  /** Its Naughty Level (0 for a gift not yet fought over). */
  naughty: number;
  /** It is the Misfit of a Lottery turn, not a gift somebody opened or holds. */
  misfit: boolean;
}

/** The gift this turn is about: the one opened (or challenged), else the Misfit up for grabs. */
export function giftOnTable(game: Game, t: MaybeTurn): TableGift {
  const id = t?.giftId || t?.misfitId || undefined;
  const gift = id ? game.gifts?.[id] : undefined;
  const misfit = !!t && !t.giftId && !!(t.misfitId || t.misfitName);
  const named = gift?.name || (misfit ? t!.misfitName : undefined) || undefined;
  return { ...(id ? { id } : {}), name: named || MYSTERY_GIFT, ...(named ? { named } : {}), naughty: Math.max(0, gift?.naughtyLevel || 0), misfit };
}

export interface BidProgress {
  sitter?: PlayerId;
  /** Everyone who may bid: all at the table but the sitter. */
  bidders: PlayerId[];
  /** Those of them whose bid is in (a pass is a bid). */
  sealed: PlayerId[];
  waiting: PlayerId[];
  /** There is someone to bid and nobody left to wait for. */
  allIn: boolean;
}

/** Who bids this turn and who has. `connectedOnly`: leave out a phone that has dropped (the room does not wait for it). */
export function bidProgress(game: Game, t: MaybeTurn, opts: { connectedOnly?: boolean } = {}): BidProgress {
  const sitter = sitterOf(t);
  const bidders = Object.entries(game.players || {})
    .filter(([id, p]) => id !== sitter && !(opts.connectedOnly && p.connected === false)).map(([id]) => id);
  const sealed = bidders.filter((id) => t?.bids?.[id] != null);
  const waiting = bidders.filter((id) => !sealed.includes(id));
  return { ...(sitter ? { sitter } : {}), bidders, sealed, waiting, allIn: bidders.length > 0 && !waiting.length };
}

export interface Between {
  /** `draw`: a gift to open and someone to open it. `endgame`: every gift is open and some players have none
   *  (the Misfit Lottery, if there is a Misfit: `misfits`). `done`: everyone holds a gift. */
  next: 'draw' | 'endgame' | 'done';
  /** Players without a gift. */
  bag: number;
  /** Gifts not yet opened. */
  wrapped: number;
  /** Gifts on the Misfit pile. */
  misfits: number;
}

/** Between two turns of the main game: what comes next. Null during a turn and outside the main game.
 *  (Who makes it happen is not said here: with settings.autoDraw the room draws, else the host.) */
export function betweenTurns(game: Game): Between | null {
  if (game.currentTurn || game.phase !== 'main') return null;
  const bag = giftless(game).length, wrapped = wrappedGifts(game), misfits = misfitPile(game).length;
  // nothing left to win (every gift open, no Misfit on the pile: a gift's holder left): the night is over, even with
  // someone still empty-handed (it used to offer a Misfit Lottery the room would not start, and wait forever)
  const over = bag === 0 || (wrapped === 0 && misfits === 0);
  return { next: over ? 'done' : wrapped > 0 ? 'draw' : 'endgame', bag, wrapped, misfits };
}
