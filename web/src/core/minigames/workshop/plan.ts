// The toy workshop's room (both teams have the same one, not mirrored, so neither has the better half): shelves and
// the crate of big parts on the left, a drop with a bridge, and on the wider right side two benches and the sleigh on one centre line, with the wrapping table by the wall between the benches.
import type { FloorParams, FloorPlan, Pt, Rect } from '../engines/floor';

export type Station = 'shelf0' | 'shelf1' | 'shelf2' | 'shelf3' | 'crate' | 'bench0' | 'bench1' | 'wrap' | 'sleigh';
export const STATIONS: Record<Station, Rect> = {
  shelf0: { x: 0, y: 23, w: 9, h: 13 }, shelf1: { x: 0, y: 39, w: 9, h: 13 }, shelf2: { x: 0, y: 55, w: 9, h: 13 }, shelf3: { x: 0, y: 71, w: 9, h: 13 },
  crate: { x: 6, y: 95, w: 23, h: 11 }, bench0: { x: 61.5, y: 26, w: 18, h: 15 }, bench1: { x: 61.5, y: 69, w: 18, h: 11 }, wrap: { x: 85, y: 48, w: 10, h: 14 }, sleigh: { x: 58.5, y: 96, w: 24, h: 10 },
};
/** The shelves, in the order of the kinds of toy whose parts they hold. */
export const SHELF_AT: Station[] = ['shelf0', 'shelf1', 'shelf2', 'shelf3'];
/** The benches, in order: a toy is built at each, so two orders are open at once. */
export const BENCHES = ['bench0', 'bench1'] as const;
/** Where a hand stands to use each (a second one at the bench takes the other end). */
export const STAND: Record<Station, Pt[]> = {
  shelf0: [{ x: 12.5, y: 30 }], shelf1: [{ x: 12.5, y: 46 }], shelf2: [{ x: 12.5, y: 62 }], shelf3: [{ x: 12.5, y: 78 }],
  crate: [{ x: 17.5, y: 92.5 }], bench0: [{ x: 58, y: 36 }, { x: 70.5, y: 44.5 }, { x: 83, y: 36 }], bench1: [{ x: 58, y: 75 }, { x: 70.5, y: 84 }, { x: 83, y: 75 }], wrap: [{ x: 81.5, y: 56 }], sleigh: [{ x: 70.5, y: 93 }],
};
/** The bridge is low down, by the big parts' box and the sleigh: a big part has a short way, and a small one for the upper
 *  bench is better thrown. The floor where it comes out is kept clear. In the units of the picture, 108 high: the wall's foot is at 16, and nobody walks so near it that a hat covers the order. */
export const PLAN: FloorPlan = { w: 95, h: 107, top: 30, solids: Object.values(STATIONS), pit: { x: 36, w: 10 }, bridge: { y: 78, h: 15 }, hole: { x: 26, y: 19 } };
export const FLOOR: FloorParams = {
  stepMs: 50, speed: 26, alone: 0.18, pair: 0.85, body: 2.6, reach: 5.5, throwMax: 46, toss: 24, flight: 50, catchR: 5, cone: 0.55, bonkMs: 700,
  lieMs: 5000, thief: 13, scare: 8, restMs: 4000,
};
/** Where a team of `n` starts: this side of the drop and that, turn about. */
export const starts = (n: number): Pt[] => [{ x: 22, y: 48 }, { x: 54, y: 48 }, { x: 22, y: 66 }, { x: 54, y: 64 }].slice(0, n);
