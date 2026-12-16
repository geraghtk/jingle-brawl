// The classic gift exchange (a white elephant): the player drawn opens a new gift or steals one already opened, and
// whoever is robbed chooses in turn, until somebody opens. Two styles of it (settings.style):
//   classic        a steal is a steal: the gift changes hands at once. No chips, no duels, no Party points.
//   classic_duels  a steal has to be won: the thief duels the holder for the gift. A thief who loses opens a new gift.
// Neither has bids, the Gambit, the Reprisal or a Misfit pile: every turn ends with one new gift opened, so a game is
// one turn a player, and then the first player drawn may swap (settings.finalSwap).
import { giftMoves } from './handover';
import { nameOf } from './names';
import { giftsAhead, startUnwrap } from './pledge';
import { config } from './settings';
import type { Config } from './settings';
import { refuse, SERVER_TIME, Tx } from './tx';
import type { Game, Gift, GiftId, Plan, PlayerId, Turn } from './types';
import { MISFIT } from './types';

export type Style = 'yuleduel' | 'classic' | 'classic_duels';
export const STYLES: readonly Style[] = ['yuleduel', 'classic', 'classic_duels'];

export const styleOf = (game: Game): Style => config(game.settings).style;
/** One of the two classic styles: open or steal, no bids. */
export const isClassic = (game: Game) => styleOf(game) !== 'yuleduel';
/** Chips are part of this game (bids, the pot, the Fund). Only the full game has them. */
export const usesChips = (game: Game) => styleOf(game) === 'yuleduel';
/** Party points and the standings are kept. Plain classic ends with who holds what, and nothing else. */
export const keepsScore = (game: Game) => styleOf(game) !== 'classic';
/** A steal is fought for in a duel. */
const duelsFor = (game: Game) => styleOf(game) === 'classic_duels';

const name = (game: Game, id: PlayerId | undefined | null) => nameOf(game, id, 'Someone');

/** How many times a gift has been stolen (a steal that was won, where a steal is a duel). */
export const stealsOf = (gift: Gift | undefined) => Math.max(0, gift?.steals || 0);
/** A gift that has been stolen as often as the house allows stays where it is (0: never frozen). */
export const frozen = (cfg: Config, gift: Gift | undefined) => cfg.stealLimit > 0 && stealsOf(gift) >= cfg.stealLimit;

/** The gifts `me` may steal in this turn: held by somebody else, not frozen, not the one just taken from them, and
 *  only while the turn has steals left (settings.stealsPerTurn; 0: no cap). */
export function stealable(game: Game, me: PlayerId, t: Turn | null | undefined = game.currentTurn): [GiftId, Gift][] {
  const cfg = config(game.settings);
  if (cfg.stealsPerTurn > 0 && (t?.classic?.steals || 0) >= cfg.stealsPerTurn) return [];
  return Object.entries(game.gifts || {}).filter(([id, g]) =>
    g.ownerId !== MISFIT && g.ownerId !== me && !!game.players?.[g.ownerId] && id !== t?.classic?.barred && !frozen(cfg, g));
}

/** The gifts the first player may swap theirs for at the end: anybody else's that is not frozen. */
export function swappable(game: Game, me: PlayerId): [GiftId, Gift][] {
  const cfg = config(game.settings);
  return Object.entries(game.gifts || {}).filter(([, g]) => g.ownerId !== MISFIT && g.ownerId !== me && !!game.players?.[g.ownerId] && !frozen(cfg, g));
}

/** `who` opens a new gift: named on their phone, or unwrapped on every screen when the gifts were entered beforehand. */
function openFor(tx: Tx, who: PlayerId, now: number) {
  if (giftsAhead(tx.game) && startUnwrap(tx, who, now, true)) return;
  tx.set('currentTurn', { phase: 'naming', activePlayerId: who, openerId: who });
}

/** It is `who`'s go: they choose (open or steal) if there is anything to steal, else they open. */
function turnFor(tx: Tx, who: PlayerId, now: number, classic: NonNullable<Turn['classic']>) {
  const after = tx.get<Game>('') as Game;
  if (stealable(after, who, { phase: 'classic_choice', classic }).length) {
    tx.set('currentTurn', { phase: 'classic_choice', activePlayerId: who, openerId: who, classic });
  } else openFor(tx, who, now);
}

/** A name has been drawn in a classic game: the first one is remembered (the last swap is theirs), and their go begins. */
export function beginClassicTurn(tx: Tx, who: PlayerId, now: number) {
  if (!tx.game.classicFirst) tx.set('classicFirst', who);
  tx.event(`🎅 ${name(tx.game, who)} drawn from the bag!`, 'gift');
  turnFor(tx, who, now, { steals: 0 });
}

/** A gift has just been opened in a classic game: the turn is over. After the last one, the first player drawn may swap. */
export function endClassicOpen(tx: Tx) {
  const after = tx.get<Game>('') as Game;
  const cfg = config(after.settings);
  const first = after.classicFirst;
  const everyoneHolds = Object.values(after.players || {}).every((p) => !!p.giftId);
  if (cfg.finalSwap && everyoneHolds && !after.classicSwapped && first && after.players?.[first]?.giftId && swappable(after, first).length) {
    tx.set('classicSwapped', true)
      .set('currentTurn', { phase: 'classic_final', activePlayerId: first, openerId: first })
      .event(`🔄 Every gift is open. ${name(after, first)} went first, so the last swap is theirs.`, 'gift');
  } else tx.set('currentTurn', null);
}

const chooser = (game: Game, phase: 'classic_choice' | 'classic_final') => {
  const t = game.currentTurn;
  return t?.phase === phase && t.activePlayerId && game.players?.[t.activePlayerId] ? t : null;
};

/** The chooser opens a new gift. */
export function classicOpen(game: Game, now: number): Plan {
  const t = chooser(game, 'classic_choice');
  if (!t) return refuse('Nobody is choosing');
  const tx = new Tx(game);
  openFor(tx, t.activePlayerId!, now);
  return tx.plan();
}

function noteHandover(tx: Tx, before: Game, first?: string | null) {
  const moves = giftMoves(before, tx.get<Game>(''), first);
  if (moves.length) tx.set('handover', { at: SERVER_TIME, moves });
}

/** The chooser steals an open gift. Plain classic: it is theirs, and the one robbed chooses next. With duels: they
 *  duel its holder for it. */
export function classicSteal(game: Game, giftId: GiftId, now: number): Plan {
  const t = chooser(game, 'classic_choice');
  if (!t) return refuse('Nobody is choosing');
  const me = t.activePlayerId!;
  if (!stealable(game, me, t).some(([id]) => id === giftId)) return refuse("That gift can't be stolen");
  const gift = game.gifts![giftId];
  const holder = gift.ownerId as PlayerId;
  const tx = new Tx(game);
  if (duelsFor(game)) {
    return tx.set('currentTurn', { phase: 'duel', challengerId: me, defenderId: holder, giftId, pot: 0, isClassicSteal: true, classic: t.classic || { steals: 0 } })
      .event(`🎯 ${name(game, me)} goes for ${name(game, holder)}'s "${gift.name}": a duel decides it!`, 'duel').plan();
  }
  tx.claim('currentTurn/resolvedBy', me)
    .set(`players/${me}/giftId`, giftId).set(`gifts/${giftId}/ownerId`, me).set(`players/${holder}/giftId`, null)
    .event(`🎯 ${name(game, me)} steals "${gift.name}" from ${name(game, holder)}!`, 'gift');
  stolen(tx, giftId, holder, t, now);
  noteHandover(tx, game, giftId);
  return tx.plan();
}

/** A gift has been stolen: count it, say so if that froze it, and the one robbed has their go. */
function stolen(tx: Tx, giftId: GiftId, robbed: PlayerId, t: Turn, now: number) {
  const cfg = config(tx.game.settings);
  const steals = stealsOf(tx.game.gifts?.[giftId]) + 1;
  tx.set(`gifts/${giftId}/steals`, steals);
  if (cfg.stealLimit > 0 && steals >= cfg.stealLimit) tx.event(`🔒 "${tx.game.gifts?.[giftId]?.name}" has been stolen ${steals} times: it stays where it is.`, 'gift');
  turnFor(tx, robbed, now, { steals: (t.classic?.steals || 0) + 1, barred: giftId });
}

/** A duel for a steal (or for the last swap) has been settled and the gifts have moved: what the turn does next.
 *  Called by `resolveDuel` in place of the Reprisal. */
export function afterClassicDuel(tx: Tx, t: Turn, winnerId: PlayerId, now: number) {
  if (t.isClassicFinal) { tx.set('currentTurn', null); return; }
  const thief = t.challengerId!, holder = t.defenderId!;
  if (winnerId === thief) stolen(tx, t.giftId!, holder, t, now);
  else {
    tx.event(`${name(tx.game, thief)} lost the duel and opens a new gift.`, 'gift');
    openFor(tx, thief, now);
  }
}

/** The first player keeps what they have: the game is over. */
export function classicKeep(game: Game): Plan {
  const t = chooser(game, 'classic_final');
  if (!t) return refuse('No last swap now');
  return new Tx(game).set('currentTurn', null).event(`${name(game, t.activePlayerId)} keeps their gift.`, 'gift').plan();
}

/** The first player swaps their gift for another. Plain classic: done. With duels: they duel its holder for the swap. */
export function classicSwap(game: Game, giftId: GiftId): Plan {
  const t = chooser(game, 'classic_final');
  if (!t) return refuse('No last swap now');
  const me = t.activePlayerId!;
  if (!swappable(game, me).some(([id]) => id === giftId)) return refuse("That gift can't be swapped for");
  const gift = game.gifts![giftId];
  const holder = gift.ownerId as PlayerId;
  const mine = game.players![me].giftId;
  if (!mine) return refuse('Nothing to swap');
  const tx = new Tx(game);
  if (duelsFor(game)) {
    return tx.set('currentTurn', { phase: 'duel', challengerId: me, defenderId: holder, giftId, pot: 0, isClassicFinal: true })
      .event(`🔄 ${name(game, me)} wants to swap for ${name(game, holder)}'s "${gift.name}": a duel decides it!`, 'duel').plan();
  }
  tx.claim('currentTurn/resolvedBy', me)
    .set(`players/${me}/giftId`, giftId).set(`gifts/${giftId}/ownerId`, me)
    .set(`players/${holder}/giftId`, mine).set(`gifts/${mine}/ownerId`, holder)
    .set('currentTurn', null)
    .event(`🔄 ${name(game, me)} swaps "${game.gifts?.[mine]?.name}" for ${name(game, holder)}'s "${gift.name}"!`, 'gift');
  noteHandover(tx, game, giftId);
  return tx.plan();
}
