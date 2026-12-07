// The Great Gift Conveyor: the names and colours its phone card and its TV stage share. The words
// themselves (kinds, pieces, stations, creature names) are core/minigames/conveyor/words.ts.
import { KINDS, PARTS } from '../core/minigames/conveyor/conveyor';
import type { ToyKind } from '../core/minigames/conveyor/conveyor';
import { KIND_NAMES, PIECE_NAMES, STATION_NAMES } from '../core/minigames/conveyor/words';
import { SIDE_COLORS } from './teamColors';

export const TEAM_COLORS: Record<string, string> = { A: SIDE_COLORS[0], B: SIDE_COLORS[1] };

/** Each kind's colour family: its main colour, a darker one and a light one. A kind is also told apart by its
 *  silhouette and its name, never by colour alone. */
export const KIND_COLORS: Record<ToyKind, { main: string; dark: string; light: string }> = {
  bear: { main: '#c0803f', dark: '#8a5626', light: '#f1d2a8' },
  robot: { main: '#8fa6c4', dark: '#5a7092', light: '#dfe8f3' },
  train: { main: '#d8453b', dark: '#9c2a24', light: '#ffd0c4' },
  car: { main: '#f2b705', dark: '#b07f00', light: '#fff0b8' },
};

/** A kind by its index ('bear' when out of range). */
export const kindAt = (i: number): ToyKind => KINDS[i] ?? KINDS[0];
/** A kind in a word ("Bear"). */
export const kindName = (i: number): string => KIND_NAMES[kindAt(i)];
/** A station's sign ("Base"). */
export const stationName = (k: number): string => STATION_NAMES[k] ?? PARTS[k] ?? '';
/** A piece in a word: kind `i`'s piece at station `k` ("Bear head"). */
export const pieceName = (i: number, k: number): string => `${kindName(i)} ${PIECE_NAMES[kindAt(i)][k] ?? ''}`.trim();
/** What a toy asks for, in a few words: its kind ("Bear"), and any station that wants another kind's piece (a mix,
 *  or a boss): "Bear, train pistons". */
export function orderName(kind: number, want: number[]): string {
  const odd = want.map((w, k) => (w !== kind ? pieceName(w, k).toLowerCase() : '')).filter(Boolean);
  return [kindName(kind), ...odd].join(', ');
}
