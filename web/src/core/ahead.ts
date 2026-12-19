// A game made ahead of the party: the host sets the day, shares the link, and the players come in early to see what
// will be played and (apart) to enter the gift they are giving. The room server keeps such a game until the day has
// passed, where a game made to play now is deleted after a day untouched (server/src/room/rooms.ts).
import { config } from './settings';
import type { Game, Settings } from './types';

const DAY = 24 * 60 * 60 * 1000;
/** How far ahead a game may be made, and how long past its day one that was never played is kept. */
export const AHEAD_MAX_MS = 30 * DAY, KEEP_PAST_DAY_MS = 3 * DAY;

/** The day as the room may take it: within the limits from `now`, else none (a game made to play now). */
export function heldPlayOn(playOn: unknown, now: number): number | undefined {
  if (typeof playOn !== 'number' || !Number.isFinite(playOn)) return undefined;
  return playOn >= now - DAY && playOn <= now + AHEAD_MAX_MS ? Math.floor(playOn) : undefined;
}
/** A room's settings with its day held to the limits (the room server calls this when a room is made). */
export function withHeldDay(settings: Settings, now: number): Settings {
  const day = heldPlayOn(settings.playOn, now);
  const out = { ...settings };
  if (day == null) delete out.playOn; else out.playOn = day;
  return out;
}

/** The day this game is waiting for: it has one and has not started (null otherwise). */
export function waitingFor(game: Pick<Game, 'phase' | 'settings'>): number | null {
  const day = config(game.settings).playOn;
  return game.phase === 'lobby' && day != null ? day : null;
}
/** Is this game still to be kept at `now`, though nobody has touched it? Until its day, and a few days past it. */
export const keptForItsDay = (game: Pick<Game, 'phase' | 'settings'>, now: number): boolean => {
  const day = waitingFor(game);
  return day != null && now < day + DAY + KEEP_PAST_DAY_MS;
};

/** The day in words, as the screens say it ("Saturday 20 December"). */
export const dayWords = (playOn: number, locale?: string) => new Date(playOn).toLocaleDateString(locale || 'en-GB', { weekday: 'long', day: 'numeric', month: 'long' });
