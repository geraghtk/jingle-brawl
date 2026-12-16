// Gifts entered before the night (settings.giftsAhead: a video-call night, where nobody can hand round a pile of
// parcels). In the lobby each player says what they are giving, with a photo if they like. At the start the room
// deals who will open whose (nobody their own). When a name is drawn the gift is unwrapped on every screen
// (the turn's `unwrapping` step) instead of the player typing what they found, and bidding opens by itself.
// Who gave what is nobody's to see until the night has ended (core/projection.ts).
import { endClassicOpen, isClassic } from './classic';
import { BOT_GIFTS } from './botPools';
import type { Rng } from './rng';
import { shuffle } from './rng';
import { config } from './settings';
import { nameOf } from './names';
import { refuse, Tx } from './tx';
import type { Game, Plan, PlayerId } from './types';

/** The longest gift name (what fits a gift card on a phone: the same as a gift named at the table). */
export const PLEDGE_NAME_MAX = 40;
/** A line about the gift, shown under its name when it is unwrapped. */
export const PLEDGE_ABOUT_MAX = 140;
/** A gift's photo: a small JPEG the phone has already shrunk, as a data URL. */
export const PHOTO_MAX = 90_000;
export const isPhoto = (v: unknown): v is string => typeof v === 'string' && v.length <= PHOTO_MAX && /^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(v);
/** The unwrap on every screen: how long it lasts, and when the paper is off and the gift can be seen. */
export const UNWRAP_MS = 6500;
export const UNWRAP_REVEAL_MS = 3200;

export interface Pledge { name?: string; /** A line about it (its giver's words, or a shop's). */ about?: string; photo?: string; opened?: boolean; /** In a view: someone else's is here, and that is all you may know. */ in?: true }

/** Text cut to `max` characters at the end of a word (a shop's product title runs long), never mid-word unless one word is all there is. */
export function clipWords(text: string, max: number): string {
  const t = text.replace(/\s+/g, ' ').trim();
  if (t.length <= max) return t;
  const cut = t.slice(0, max + 1);
  const at = cut.lastIndexOf(' ');
  return (at >= max * 0.5 ? cut.slice(0, at) : t.slice(0, max)).replace(/[\s,;:|\-]+$/, '');
}

export const giftsAhead = (game: Game): boolean => config(game.settings).giftsAhead;
/** Whose gift is still to be entered (people only: a bot is given one at the start). */
export function missingPledges(game: Game): PlayerId[] {
  return Object.entries(game.players || {}).filter(([id, p]) => !p.isBot && !game.pledges?.[id]?.name && !game.pledges?.[id]?.in).map(([id]) => id);
}

/** A player says what they are giving (the lobby only; they can change it until the night starts). */
export function pledgeGift(game: Game, pid: PlayerId, giftName: string, photo: string | undefined, aboutIt?: string): Plan {
  if (!giftsAhead(game)) return refuse('Gifts are unwrapped at the table in this game');
  if (game.phase !== 'lobby') return refuse('The game has started');
  if (!game.players?.[pid]) return refuse('Join the game first');
  const name = giftName.trim().replace(/[<>]/g, '').slice(0, PLEDGE_NAME_MAX).trim();
  if (!name) return refuse('Name your gift');
  if (photo !== undefined && !isPhoto(photo)) return refuse('That picture could not be used');
  const about = (aboutIt || '').replace(/[<>]/g, '').replace(/\s+/g, ' ').trim().slice(0, PLEDGE_ABOUT_MAX).trim();
  return new Tx(game).set(`pledges/${pid}`, { name, ...(about ? { about } : {}), ...(photo ? { photo } : {}) }).plan();
}

/** The night starts: bots bring a gift, and everyone is dealt someone else's to open (one ring through the table
 *  in a shuffled order, so nobody opens their own and the last player is never left with theirs). */
export function dealPledges(tx: Tx, r: Rng): void {
  const game = tx.game;
  const ids = Object.keys(game.players || {});
  const taken = new Set(Object.values(game.pledges || {}).map((p) => p.name));
  for (const id of ids) {
    if (game.pledges?.[id]?.name) continue;
    const free = BOT_GIFTS.filter((g) => !taken.has(g));
    const name = (free.length ? free : BOT_GIFTS)[Math.floor(r() * (free.length || BOT_GIFTS.length))];
    taken.add(name);
    tx.set(`pledges/${id}`, { name });
  }
  const ring = shuffle(ids, r);
  tx.set('pledgeFor', Object.fromEntries(ring.map((id, i) => [id, ring[(i + 1) % ring.length]])));
}

/** The gift `opener` unwraps: the one they were dealt; if that is gone (its giver left, or they joined late), any
 *  that is still wrapped and not their own; null when there is none (they say what they unwrapped, as in a room). */
export function pledgeToOpen(game: Game, opener: PlayerId): PlayerId | null {
  const wrapped = (id: PlayerId | undefined) => !!id && !!game.pledges?.[id]?.name && !game.pledges[id].opened;
  const dealt = game.pledgeFor?.[opener];
  if (wrapped(dealt) && dealt !== opener) return dealt!;
  const taken = new Set(Object.entries(game.pledgeFor || {}).filter(([o]) => o !== opener && !game.players?.[o]?.giftId && !!game.players?.[o]).map(([, g]) => g));
  const left = Object.keys(game.pledges || {}).filter((id) => wrapped(id) && id !== opener);
  return left.find((id) => !taken.has(id)) ?? left[0] ?? null;
}

/** A name was drawn on a night of gifts entered beforehand: their gift is unwrapped on every screen. Nothing is
 *  made yet (the gift, and whose it now is, come when the paper is off: `finishUnwrap`), so no list of gifts can
 *  give it away while the box is still wrapped. False: there is no gift for them to unwrap (the caller falls back
 *  to naming one). */
export function startUnwrap(tx: Tx, opener: PlayerId, now: number, quiet = false): boolean {
  const game = tx.game;
  const giver = pledgeToOpen(game, opener);
  if (!giver) return false;
  tx.set('currentTurn', { phase: 'unwrapping', activePlayerId: opener, openerId: opener, unwrapAt: now, unwrap: { giver } });
  if (!quiet) tx.event(`🎅 ${nameOf(game, opener, 'Someone')} drawn from the bag!`, 'gift');
  return true;
}

/** What a screen is given of the gift being unwrapped: its name and photo, never who it is from. */
export function unwrapView(game: Game): { name: string; about?: string; photo?: string } | null {
  const giver = game.currentTurn?.phase === 'unwrapping' ? game.currentTurn.unwrap?.giver : undefined;
  const pledge = giver ? game.pledges?.[giver] : undefined;
  return pledge?.name ? { name: pledge.name, ...(pledge.about ? { about: pledge.about } : {}), ...(pledge.photo ? { photo: pledge.photo } : {}) } : null;
}

/** The unwrap has played: the gift is the Opener's and bidding opens (the room's own step, or the host moving on). */
export function finishUnwrap(game: Game, giftId: string, now: number, byHost = false): Plan {
  const t = game.currentTurn;
  const giver = t?.phase === 'unwrapping' ? t.unwrap?.giver : undefined;
  const pledge = giver ? game.pledges?.[giver] : undefined;
  if (!t || !giver || !pledge?.name || !t.openerId) return refuse('Nothing is being unwrapped');
  if (!byHost && now < (t.unwrapAt || 0) + UNWRAP_MS) return refuse('Still unwrapping');
  const opener = t.openerId;
  const tx = new Tx(game).claim(`pledges/${giver}/opened`, true)
    .set(`gifts/${giftId}`, { name: pledge.name, naughtyLevel: 0, ownerId: opener, createdAt: now })
    .set(`players/${opener}/giftId`, giftId)
    .set(`givers/${giftId}`, giver)
    .set(`pledges/${giver}`, { name: pledge.name, opened: true });
  if (pledge.photo) tx.set(`giftPhotos/${giftId}`, pledge.photo);
  if (isClassic(game)) {   // nothing to bid on: the gift is theirs and the turn is over
    tx.event(`📦 ${nameOf(game, opener, 'Someone')} opened "${pledge.name}"`, 'gift');
    endClassicOpen(tx);
    return tx.plan();
  }
  return tx.set('currentTurn', { phase: 'bidding', activePlayerId: opener, openerId: opener, giftId })
    .event(`📦 Opened "${pledge.name}" - Bidding is open!`, 'gift').plan();
}

/** Once the night has ended: who gave each gift and who holds it now, for "send it to". */
export function sendList(game: Game): { giftId: string; gift: string; from: PlayerId; to: PlayerId | null }[] {
  if (game.phase !== 'ended') return [];
  return Object.entries(game.givers || {}).filter(([giftId]) => !!game.gifts?.[giftId]).map(([giftId, from]) => {
    const g = game.gifts![giftId];
    return { giftId, gift: g.name, from, to: g.ownerId && g.ownerId !== 'misfit' && game.players?.[g.ownerId] ? g.ownerId : null };
  });
}
