// Reindeer Ring Toss as a screen receives it (ringtoss.ts publicView / projectForPlayer): the types
// the TV, the console and the phone share, and the normaliser for a view as it arrives. No DOM, and
// nothing from the screens.
import type { FlightParams } from '../engines/projectile';
import type { Peg } from '../engines/targets';
import type { Stage, Throw } from './ringtoss';

/** A throw as the screens get it: all of the room's Throw but `off` (the last tiebreak's measure), with its thrower's
 *  run of ringers as it stood at this ring (`run`: absent for a miss, a practice ring or none). */
export type RingThrow = Omit<Throw, 'off'> & { run?: number };

export interface RingView {
  stage: Stage;
  stageEndsAt: number; pool: string[]; left: Record<string, number>; scores: Record<string, number>; tiebreakRound: number;
  /** The scored round: rings come `batch` at a time; a used-up batch is back at `reloadAt[pid]`. */
  batch: number; reloadMs: number; reloadAt: Record<string, number>;
  /** Each player's targets since their last full set, and their full sets (each worth setBonus). */
  got: Record<string, string[]>; sets: Record<string, number>; setBonus: number;
  /** The rings of the last few seconds (they travel as a map by number: `ringView` makes the list, oldest first). */
  practiceThrows: number; flight: FlightParams; pegs: Peg[]; throws: RingThrow[];
  /** Everyone's ringers in a row, now (the rings they are counted from are not all sent). */
  runs: Record<string, number>;
  me?: string; myLeft?: number; myScore?: number; nextAt?: number;
}

/** A view as it arrives: empty lists and maps don't travel (the finished game has no rings left). */
export const ringView = (raw: unknown): RingView => {
  const v = (raw || {}) as RingView;
  const throws = (Array.isArray(v.throws) ? v.throws : Object.values((v.throws || {}) as Record<string, RingThrow>)).slice().sort((a, b) => a.n - b.n);
  return { ...v, pool: v.pool || [], left: v.left || {}, scores: v.scores || {}, throws, pegs: v.pegs || [],
    reloadAt: v.reloadAt || {}, got: v.got || {}, sets: v.sets || {}, runs: v.runs || {} };
};
