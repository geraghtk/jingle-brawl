// The standings between turns, and the opening word on what the Party Score is for.
//
// Standings: when a turn (or a bonus round) is over and somebody's Party Score has changed since the board was last
// shown, the room shows it again on the shared screen with who moved, and the next name waits `STANDINGS_MS` for it.
// What is kept is the scores then and now (`game.standings`), so every screen works out the same movement.
//
// The opening word: when the game starts, the shared screen says what the Party Score is and what it is for, until the
// host presses Continue (or `INTRO_MS` has passed: nothing here can hold a party up).
import { keepsScore } from './classic';
import { partyScore } from './scoring';
import { betweenTurns } from './turn';
import { refuse, Tx } from './tx';
import type { Game, Plan, PlayerId } from './types';

export const STANDINGS_MS = 8000;
export const INTRO_MS = 60_000;

export interface Standings { at: number; was?: Record<PlayerId, number>; now?: Record<PlayerId, number> }

export const scoresOf = (game: Game): Record<PlayerId, number> =>
  Object.fromEntries(Object.entries(game.players || {}).map(([id, p]) => [id, partyScore(p)]));

/** A turn is over and a score has changed since the board was last shown. */
export function standingsDue(game: Game): boolean {
  if (!keepsScore(game) || !betweenTurns(game)) return false;
  const shown = game.standings?.now || {};
  return Object.entries(scoresOf(game)).some(([id, s]) => s !== (shown[id] || 0));
}

export function showStandings(game: Game, now: number): Plan {
  if (!standingsDue(game)) return refuse('Nothing has changed on the board');
  const scores = scoresOf(game);
  // (zeros are left out: an empty object does not survive storage, and nothing is a zero)
  const kept = (o: Record<PlayerId, number>) => Object.fromEntries(Object.entries(o).filter(([id, s]) => s > 0 && game.players?.[id]));
  return new Tx(game).set('standings', { at: now, was: kept(game.standings?.now || {}), now: kept(scores) }).plan();
}

/** The board is up on the shared screen (the next name waits for it). */
export const standingsUntil = (game: Game): number => (game.standings?.at ? game.standings.at + STANDINGS_MS : 0);
export const standingsUp = (game: Game, now: number): boolean => !!game.standings?.at && !!betweenTurns(game) && now < standingsUntil(game);

export interface StandingRow {
  id: PlayerId; name: string; score: number; place: number;
  /** Points gained since the board was last shown. */
  gained: number;
  /** Places climbed (a minus: places lost) since then; 0 the first time anybody has a score. */
  moved: number;
}

const places = (scores: Record<PlayerId, number>, ids: PlayerId[]): Record<PlayerId, number> => {
  const all = ids.map((id) => scores[id] || 0);
  return Object.fromEntries(ids.map((id) => [id, 1 + all.filter((s) => s > (scores[id] || 0)).length]));
};

/** The board, best first (ties share a place), with what each player gained and how far they moved. */
export function standingRows(game: Game): StandingRow[] {
  const ids = Object.keys(game.players || {});
  const now = scoresOf(game), was = game.standings?.was || {};
  const before = Object.values(was).some((s) => s > 0);
  const pNow = places(now, ids), pWas = places(was, ids);
  return ids.map((id) => ({
    id, name: game.players![id].name || '?', score: now[id] || 0, place: pNow[id],
    gained: Math.round(((now[id] || 0) - (was[id] || 0)) * 100) / 100, moved: before ? pWas[id] - pNow[id] : 0,
  })).sort((a, b) => b.score - a.score || a.name.localeCompare(b.name));
}

/** Who leads, marked on their seat on the shared screen for the whole game: nobody until somebody has a point. */
export function leaderOf(game: Game): { ids: PlayerId[]; score: number } | null {
  if (!keepsScore(game) || game.phase === 'lobby') return null;
  const scores = scoresOf(game);
  const best = Math.max(0, ...Object.values(scores));
  return best > 0 ? { ids: Object.keys(scores).filter((id) => scores[id] === best), score: best } : null;
}

// --- the opening word ---------------------------------------------------------------------------------------------

/** The opening word is on the shared screen: the game has just started and nobody has pressed Continue. */
export const introUp = (game: Game, now: number): boolean =>
  typeof game.intro === 'number' && game.phase === 'main' && !game.currentTurn && now < game.intro + INTRO_MS;

export function endIntro(game: Game): Plan {
  if (typeof game.intro !== 'number') return refuse('The game is already under way');
  return new Tx(game).set('intro', null).plan();
}
