// Host admin: fix-ups when a phone dies or something goes wrong. Every edit keeps
// player.giftId and gift.ownerId consistent (a Misfit always has ownerId 'misfit').
import { own, refuse, Tx } from './tx';
import { nameOf } from './names';
import { config } from './settings';
import type { Game, Plan, PlayerId } from './types';
import { MISFIT } from './types';

const name = (game: Game, id: PlayerId | null | undefined) => nameOf(game, id, 'Unknown');
/** Ids here come from the host's console over the network: a player or gift is one the game really has. */
const isPlayer = (game: Game, id: string) => own(game.players, id);
const isGift = (game: Game, id: string) => own(game.gifts, id);

function toMisfit(tx: Tx, giftId: string, now: number, naughtyLevel = 0) {
  tx.set(`gifts/${giftId}/ownerId`, MISFIT).set(`gifts/${giftId}/misfitOrder`, now).set(`gifts/${giftId}/naughtyLevel`, naughtyLevel);
}

export function setChips(game: Game, playerId: PlayerId, chips: number): Plan {
  if (!isPlayer(game, playerId)) return refuse('No such player');
  const n = Math.max(0, Math.min(9999, Math.floor(chips) || 0));
  return new Tx(game).set(`players/${playerId}/chips`, n).event(`⚙️ Admin: Set ${name(game, playerId)}'s chips to ${n}`, 'gift').plan();
}

export function removePlayerGift(game: Game, playerId: PlayerId, now: number): Plan {
  const giftId = isPlayer(game, playerId) ? game.players![playerId].giftId : null;
  if (!giftId) return refuse('Player has no gift');
  const tx = new Tx(game).set(`players/${playerId}/giftId`, null);
  toMisfit(tx, giftId, now);
  return tx.event(`⚙️ Admin: Moved ${name(game, playerId)}'s gift to Misfit pile`, 'gift').plan();
}

/** The host takes a player out of the game: their phone loses its seat for good (core/door.ts keeps them out
 *  after that). In the lobby at any time; once the night has started only between turns, so no bid, duel or game
 *  is left without one of its people, and their gift goes to the Misfit pile. Not after the start of a night with
 *  gifts entered beforehand: there every player is somebody's giver and somebody's opener. Removing someone in
 *  the lobby shuts the door too: after it, each new name waits for the host. */
export function removePlayer(game: Game, playerId: PlayerId, now: number): Plan {
  if (!isPlayer(game, playerId)) return refuse('No such player');
  if (game.phase === 'ended') return refuse('The game is over');
  if (game.currentTurn) return refuse(game.phase === 'lobby' ? 'Finish the practice game first' : 'Finish this turn first, then remove them');
  if (game.phase !== 'lobby' && config(game.settings).giftsAhead) return refuse('In a game with gifts entered beforehand, a player cannot be removed once the game has started');
  const who = name(game, playerId);
  const tx = new Tx(game);
  const giftId = game.players![playerId].giftId;
  if (giftId && isGift(game, giftId)) toMisfit(tx, giftId, now, game.gifts![giftId].naughtyLevel || 0);
  for (const key of ['pledges', 'satOut'] as const) if (game[key] && own(game[key]!, playerId)) tx.set(`${key}/${playerId}`, null);
  // someone had to be put out: from now on new names wait for the host, in the lobby too (or they walk straight back in)
  if (game.phase === 'lobby') tx.set('settings/joinApproval', true);
  return tx.set(`players/${playerId}`, null).event(`🚪 The host removed ${who} from the game${giftId ? '. Their gift went to the Misfit pile' : ''}`, 'gift').plan();
}

/** Rename / re-level / re-own a gift. newOwnerId null = Misfit pile. */
export function saveGift(game: Game, giftId: string, given: { name?: string; naughtyLevel: number; ownerId: PlayerId | null }, now: number): Plan {
  if (!isGift(game, giftId)) return refuse('No such gift');
  const gift = game.gifts![giftId];
  // the Misfit pile is no owner (never a player called 'misfit'); any other owner must be at the table
  const edit = { ...given, ownerId: given.ownerId === MISFIT ? null : given.ownerId };
  if (edit.ownerId && !isPlayer(game, edit.ownerId)) return refuse('No such player');
  const nm = edit.name?.trim() || gift.name;
  const tx = new Tx(game).set(`gifts/${giftId}/name`, nm).set(`gifts/${giftId}/naughtyLevel`, edit.naughtyLevel);
  const old = gift.ownerId;
  if (edit.ownerId) tx.set(`gifts/${giftId}/ownerId`, edit.ownerId);
  else if (old !== MISFIT) toMisfit(tx, giftId, now, edit.naughtyLevel);
  if (old && old !== MISFIT && old !== edit.ownerId) tx.set(`players/${old}/giftId`, null);
  if (edit.ownerId) {
    const theirs = game.players?.[edit.ownerId]?.giftId;
    if (theirs && theirs !== giftId) toMisfit(tx, theirs, now); // one gift each
    tx.set(`players/${edit.ownerId}/giftId`, giftId);
  }
  return tx.event(`⚙️ Admin: Updated "${nm}" (😈${edit.naughtyLevel})`, 'gift').plan();
}

export function moveGiftToMisfit(game: Game, giftId: string, now: number): Plan {
  if (!isGift(game, giftId)) return refuse('No such gift');
  const gift = game.gifts![giftId];
  const tx = new Tx(game);
  toMisfit(tx, giftId, now);
  if (gift.ownerId !== MISFIT) tx.set(`players/${gift.ownerId}/giftId`, null);
  return tx.event(`⚙️ Admin: Moved "${gift.name}" to Misfit pile`, 'gift').plan();
}

export function deleteGift(game: Game, giftId: string): Plan {
  if (!isGift(game, giftId)) return refuse('No such gift');
  const gift = game.gifts![giftId];
  const tx = new Tx(game).set(`gifts/${giftId}`, null);
  if (gift.ownerId !== MISFIT) tx.set(`players/${gift.ownerId}/giftId`, null);
  return tx.event(`⚙️ Admin: Deleted "${gift.name}"`, 'gift').plan();
}

/** Add a gift by hand — to the Misfit pile or straight to a player (who must not hold one). */
export function addGift(game: Game, giftId: string, giftName: string, ownerId: PlayerId | typeof MISFIT, now: number): Plan {
  const nm = giftName.trim();
  if (!nm) return refuse('Please enter a gift name');
  const tx = new Tx(game);
  if (ownerId === MISFIT) {
    tx.set(`gifts/${giftId}`, { name: nm, naughtyLevel: 0, ownerId: MISFIT, misfitOrder: now, createdAt: now });
  } else {
    if (!isPlayer(game, ownerId)) return refuse('No such player');
    const theirs = game.players![ownerId].giftId;
    if (theirs) toMisfit(tx, theirs, now);
    tx.set(`gifts/${giftId}`, { name: nm, naughtyLevel: 0, ownerId, createdAt: now }).set(`players/${ownerId}/giftId`, giftId);
  }
  return tx.event(`Added gift: "${nm}"`, 'gift').plan();
}

export const resetTurn = (game: Game): Plan => new Tx(game).set('currentTurn', null).set('minigame', null).event('⚙️ Admin: Reset turn', 'gift').plan();

/** Put players + gifts back as they were before the last duel was resolved. */
/** The host looks at the sealed bids before the reveal: their console shows the amounts from now
 *  on (projection.ts), and the table's log says so. Nobody else sees them. */
export function peekBids(game: Game): Plan {
  const t = game.currentTurn;
  if (!t || (t.phase !== 'bidding' && t.phase !== 'endgame_bidding')) return refuse('No sealed bids to look at');
  if (t.hostPeeked) return refuse('Already peeked');
  return new Tx(game).set('currentTurn/hostPeeked', true).event('👀 The host peeked at the sealed bids', 'bid').plan();
}

/** Put players and gifts back as they were before the last duel was resolved. */
export function undoDuel(game: Game): Plan {
  if (!game.undo) return refuse('No duel to undo');
  return new Tx(game).set('players', game.undo.players || {}).set('gifts', game.undo.gifts || {}).set('undo', null)
    .set('handover', null)   // (the gifts are back where they were: nothing to hand over)
    .event('⚙️ Admin: Restored previous state', 'gift').plan();
}
