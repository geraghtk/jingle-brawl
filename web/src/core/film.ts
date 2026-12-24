// The how-to-play film on the shared screen: after Start when the host asked for it (settings.openingFilm), or from the
// lobby whenever the host presses Play the film.
//
// The room keeps the time; a shared screen plays the picture. A film nobody can see must not hold a party up, so the
// room starts by waiting: a shared screen says when its film is running (`rolling`), and if none has within
// `FILM_WAIT_MS` (no screen open, the file did not load, a browser that cannot play it) the game goes on without it.
// Once it is rolling, `at` is when it began, so a screen opened late joins in at the right place.
import { styleOf } from './classic';
import { config, minCost } from './settings';
import { refuse, SERVER_TIME, Tx } from './tx';
import type { Game, Plan, ServerTime } from './types';

export const FILM_SRC = 'site/tour.mp4';
/** How long the film runs (web/public/site/tour.mp4). */
export const FILM_MS = 172_200;
/** How long the room waits for a shared screen to say the film is running. */
export const FILM_WAIT_MS = 12_000;
/** After its running time, how long a film that stalled on the way has to say it is over. */
export const FILM_LATE_MS = 15_000;
/** A film cannot be over sooner than this before its end, whatever a screen says. */
const FILM_EARLY_MS = 3000;

export interface Film { at: number | ServerTime; rolling?: boolean }
/** What a shared screen may say about the film: it is running here, or it has reached the end here. */
export type FilmReport = 'rolling' | 'over';

/** The film tells the full game: a classic exchange has no bids, and a practice room no night to explain. */
export const filmFits = (game: Game): boolean => styleOf(game) === 'yuleduel' && !game.settings?.practiceOnly && !game.cup;
/** The film comes on by itself when the host presses Start: asked for, and this table has not just watched it. */
export const filmAtStart = (game: Game): boolean => config(game.settings).openingFilm && filmFits(game) && !game.filmSeen;
/** The film is on (or the room is waiting for a shared screen to start it). */
export const filmUp = (game: Game): boolean => !!game.film && !game.currentTurn && (game.phase === 'lobby' || game.phase === 'main');
export const mayPlayFilm = (game: Game): boolean => game.phase === 'lobby' && !game.currentTurn && !game.film && filmFits(game);

export const filmStart = (game: Game): number => (typeof game.film?.at === 'number' ? game.film.at : 0);
/** When the room moves on whatever the screens say. */
export const filmDeadline = (game: Game): number => (!filmUp(game) ? 0 : filmStart(game) + (game.film!.rolling ? FILM_MS + FILM_LATE_MS : FILM_WAIT_MS));

/** The host, in the lobby: play it now. */
export function playFilm(game: Game): Plan {
  if (!mayPlayFilm(game)) return refuse('The film cannot be played now');
  return new Tx(game).set('film', { at: SERVER_TIME }).plan();
}

/** The film is over, skipped by the host, or never came on. In a game that has started, the opening word is next, and
 *  the game's clock starts now (three minutes of film are not the pace of a turn: core/bonus.ts). */
export function endFilm(game: Game, how: 'over' | 'skipped' | 'missing'): Plan {
  if (!game.film) return refuse('The film is not on');
  const tx = new Tx(game).set('film', null);
  // (skipped in the lobby is not seen: guests who arrive later get it at the start)
  if (how === 'over' || (how === 'skipped' && game.phase === 'main')) tx.set('filmSeen', true);
  if (game.phase === 'main' && !game.currentTurn) tx.set('intro', SERVER_TIME).set('startedAt', SERVER_TIME);
  if (how === 'missing') tx.event('🎬 No shared screen could play the film, so on we go without it.');
  return tx.plan();
}

/** The room's own step: nobody is playing it, or its time is up. */
export const filmTimeUp = (game: Game): Plan => endFilm(game, game.film?.rolling ? 'over' : 'missing');

/** A shared screen's word on the film. Anyone with the room code can open one, so it can only start the clock or end
 *  a film that is at its end: never cut one short. */
export function reportFilm(game: Game, what: FilmReport, now: number): Plan {
  if (!filmUp(game)) return refuse('The film is not on');
  if (what === 'rolling') return game.film!.rolling ? refuse('The film is already running') : new Tx(game).set('film', { at: now, rolling: true }).plan();
  if (!game.film!.rolling || now < filmStart(game) + FILM_MS - FILM_EARLY_MS) return refuse('The film is not over yet');
  return endFilm(game, 'over');
}

/** Where this game differs from what the film says (its numbers are the usual rules), in a few words each. */
export function filmDiffers(game: Game): string[] {
  const c = config(game.settings);
  const out: string[] = [];
  const chips = (n: number) => `${n} chip${n === 1 ? '' : 's'}`;
  if (c.maxBid !== 4) out.push(c.maxBid >= 99 ? 'Bid as much as you like' : `Bid up to ${chips(c.maxBid)}`);
  if (c.baseCost !== 1) out.push(`A Naughty 3 gift costs ${chips(minCost(c, 3))} to challenge for`);
  if (c.maxWinnerPayout !== 2) out.push(c.maxWinnerPayout >= 99 ? 'The winner takes the whole pot' : `The winner takes ${chips(c.maxWinnerPayout)} at most`);
  if (c.loserDividendRule === 'everyone') out.push('Everyone who loses a duel gets 1 chip');
  if (c.loserDividendRule === 'nobody') out.push('Losing a duel pays nothing');
  if (c.maxReprisalDepth === 0) out.push('No Reindeer Reprisals');
  if (c.giftsAhead) out.push('Gifts are unwrapped on this screen');
  return out;
}
