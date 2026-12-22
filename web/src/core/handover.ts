// Gifts changing hands. When a duel is settled (or a Misfit is claimed by Reprisal) the room records which gifts
// moved and between whom (`game.handover`), so the shared screen can say it and, in one room, each person in a
// move is told on their own device what to hand over and what to collect. A game on a video call (gifts entered
// beforehand) has nothing to pass across a table: its shared screen says who has what now, and the devices say
// nothing until the end, when each is told where to send its gift (core/pledge.ts).
import { nameOf, theGift } from './names';
import { giftsAhead } from './pledge';
import type { Game, Owner, PlayerId } from './types';
import { MISFIT } from './types';
import { misfitWhy } from './labels';

export interface GiftMove { gift: string; from: Owner; to: Owner }
export interface Handover { at: number | { '.sv': string }; moves?: GiftMove[] }

/** How long the shared screen keeps the hand-over up. The room does not wait for it. */
export const HANDOVER_SHOW_MS = 15000;

/** The gifts whose holder differs between two states of the game: the one to a player first, the pile last. */
export function giftMoves(before: Game, after: Game, first?: string | null): GiftMove[] {
  const moves: Array<GiftMove & { id: string }> = [];
  for (const [id, g] of Object.entries(after.gifts || {})) {
    const from = before.gifts?.[id]?.ownerId;
    if (from == null || g.ownerId == null || from === g.ownerId) continue;
    moves.push({ id, gift: g.name, from, to: g.ownerId });
  }
  const rank = (m: GiftMove & { id: string }) => (m.id === first ? 0 : m.to === MISFIT ? 2 : 1);
  return moves.sort((a, b) => rank(a) - rank(b)).map(({ gift, from, to }) => ({ gift, from, to }));
}

/** The room's last hand-over, with its moves as a list (an empty one vanishes in storage). */
export function handoverOf(game: Game): { at: number; moves: GiftMove[] } | null {
  const h = game.handover;
  if (!h || typeof h.at !== 'number') return null;
  const moves = Object.values(h.moves || {}).filter((m) => m && m.gift && m.from != null && m.to != null);
  return moves.length ? { at: h.at, moves } : null;
}

/** Gifts are in the room and can be passed from hand to hand. */
export const giftsInRoom = (game: Game): boolean => !giftsAhead(game);

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** The shared screen's lines: who hands what to whom (in one room), or who has what now (on a video call). */
export function handoverLines(game: Game): string[] {
  const h = handoverOf(game);
  if (!h) return [];
  const name = (id: PlayerId) => nameOf(game, id, 'Someone');
  const room = giftsInRoom(game);
  return h.moves.map((m) => {
    const gift = theGift(m.gift);
    if (m.to === MISFIT) return room && m.from !== MISFIT ? `${name(m.from)} puts ${gift} on the Misfit pile` : `${cap(gift)} goes to the Misfit pile`;
    if (!room) return `${name(m.to)} now has ${gift}`;
    return m.from === MISFIT ? `${name(m.to)} takes ${gift} from the Misfit pile` : `${name(m.from)} hands ${gift} to ${name(m.to)}`;
  });
}

/** What one person has to do about the last hand-over, on their own device. Empty: nothing, or not a game in one room. */
export function myHandover(game: Game, me: PlayerId): string[] {
  const h = handoverOf(game);
  if (!h || !giftsInRoom(game)) return [];
  const name = (id: PlayerId) => nameOf(game, id, 'Someone');
  const out: string[] = [];
  for (const m of h.moves) {
    const gift = theGift(m.gift);
    if (m.from === me) out.push(m.to === MISFIT ? `Put ${gift} on the Misfit pile.` : `Hand ${gift} to ${name(m.to)}.`);
    else if (m.to === me) out.push(m.from === MISFIT ? `Take ${gift} from the Misfit pile.` : `Collect ${gift} from ${name(m.from)}.`);
  }
  return out;
}

/** A gift has just gone to the Misfit pile: why that is not the end of it, for the shared screen (null: none has). */
export function misfitLine(game: Game): string | null {
  const m = handoverOf(game)?.moves.find((x) => x.to === MISFIT && x.from !== MISFIT);
  return m ? misfitWhy(theGift(m.gift)) : null;
}
