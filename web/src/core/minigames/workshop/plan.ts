// The toy workshop's room (both teams have the same one, not mirrored, so neither has the better half): shelves and
// the crate of big parts on the left, a drop with a bridge, and two benches, the wrapping table and the sleigh on the right.
import type { FloorParams, FloorPlan, Pt, Rect } from '../engines/floor';

export type Station = 'shelf0' | 'shelf1' | 'shelf2' | 'shelf3' | 'crate' | 'bench0' | 'bench1' | 'wrap' | 'sleigh';
export const STATIONS: Record<Station, Rect> = {
  shelf0: { x: 0, y: 23, w: 9, h: 13 }, shelf1: { x: 0, y: 39, w: 9, h: 13 }, shelf2: { x: 0, y: 55, w: 9, h: 13 }, shelf3: { x: 0, y: 71, w: 9, h: 13 },
  crate: { x: 13, y: 95, w: 23, h: 11 }, bench0: { x: 66, y: 30, w: 18, h: 15 }, bench1: { x: 69, y: 66, w: 18, h: 11 }, wrap: { x: 85, y: 50, w: 10, h: 14 }, sleigh: { x: 59, y: 96, w: 24, h: 10 },
};
/** The shelves, in the order of the kinds of toy whose parts they hold. */
export const SHELF_AT: Station[] = ['shelf0', 'shelf1', 'shelf2', 'shelf3'];
/** The benches, in order: a toy is built at each, so two orders are open at once. */
export const BENCHES = ['bench0', 'bench1'] as const;
/** Where a hand stands to use each (a second one at the bench takes the other end). */
export const STAND: Record<Station, Pt[]> = {
  shelf0: [{ x: 12.5, y: 30 }], shelf1: [{ x: 12.5, y: 46 }], shelf2: [{ x: 12.5, y: 62 }], shelf3: [{ x: 12.5, y: 78 }],
  crate: [{ x: 24.5, y: 92.5 }], bench0: [{ x: 62.5, y: 40 }, { x: 75, y: 48.5 }, { x: 88, y: 40 }], bench1: [{ x: 65.5, y: 72 }, { x: 78, y: 81 }, { x: 91, y: 72 }], wrap: [{ x: 81.5, y: 58 }], sleigh: [{ x: 71, y: 93 }],
};
/** The bridge is low down, by the big parts' box and the sleigh: a big part has a short way, and a small one for the upper
 *  bench is better thrown. The floor where it comes out is kept clear. In the units of the picture, 108 high: the wall's foot is at 16, and nobody walks so near it that a hat covers the order. */
export const PLAN: FloorPlan = { w: 95, h: 107, top: 30, solids: Object.values(STATIONS), pit: { x: 43, w: 10 }, bridge: { y: 78, h: 15 }, hole: { x: 26, y: 19 } };
export const FLOOR: FloorParams = {
  stepMs: 50, speed: 26, alone: 0.35, pair: 0.85, body: 2.6, reach: 5.5, throwMax: 46, toss: 24, flight: 50, catchR: 5, cone: 0.55, bonkMs: 700,
  lieMs: 5000, thief: 13, scare: 8, restMs: 4000,
};
/** Where a team of `n` starts: this side of the drop and that, turn about. */
export const starts = (n: number): Pt[] => [{ x: 26, y: 48 }, { x: 62, y: 58 }, { x: 26, y: 66 }, { x: 62, y: 76 }].slice(0, n);
