// The duel wheel's motion, from the room's clock alone: every screen, and one that joins late, draws the same
// angle for the same moment. Pure (no DOM): the component reads it every frame (ui/DuelWheel.tsx).
//
// Angles are degrees, clockwise, the wheel's turn from rest. The pointer is at 12 o'clock; slice i covers
// [i, i + 1) * seg of the wheel, measured clockwise from the top at rest, so the pointer reads the wheel at
// (-angle) mod 360. The spin: a short wind-back, a kick, a long slowing, a last slow turn that creeps a hair
// past the stop, and a settle back onto it, done exactly at spunAt + SPIN_MS.
import { SPIN_MS, WHEEL_HOLD_MS } from '../core/duelgame';

/** The wind-back before the kick (ms) and how far (deg). */
export const WIND_MS = 360;
export const WIND_DEG = 11;
/** The settle back onto the stop at the end (ms). */
export const SETTLE_MS = 520;
/** Whole turns before the last part-turn to the stop. */
export const TURNS = 3;
/** Where in the winning slice it may stop: never nearer an edge than this share of the slice. */
export const EDGE_MARGIN = 0.22;

export interface SpinFacts { n: number; index: number; spunAt: number }

const mod = (a: number, m: number) => ((a % m) + m) % m;

/** A small seeded hash in [0, 1): the same on every screen for the same spin. */
export function spinHash(spunAt: number, index: number, salt = 0): number {
  let h = (Math.floor(spunAt) ^ Math.imul(index + 1, 0x9e3779b1) ^ Math.imul(salt + 7, 0x85ebca6b)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x846ca68b) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

/** The share of the winning slice the pointer stops at: seeded, off centre, clear of both edges. A big slice
 *  keeps nearer its middle (its label then reads upright at the top); one option stops dead centre. */
export function landShare(f: SpinFacts): number {
  if (f.n <= 1) return 0.5;
  const seg = 360 / f.n;
  const spread = Math.min(0.5 - EDGE_MARGIN, 26 / seg);
  return 0.5 + (spinHash(f.spunAt, f.index) * 2 - 1) * spread;
}

/** How far past the stop the last turn creeps before it settles back (deg): well inside the slice. */
export function overshoot(n: number): number {
  return Math.min(3.5, 0.1 * (360 / Math.max(1, n)));
}

/** The angle before the spin: the pointer in the middle of the first slice, not on a peg. */
export const restAngle = (n: number) => -180 / Math.max(1, n);

/** Where it stops (deg, unwrapped): the pointer at the seeded share of the winning slice. */
export function finalAngle(f: SpinFacts): number {
  const n = Math.max(1, f.n), seg = 360 / n;
  const start = restAngle(n);
  const target = -(f.index + landShare(f)) * seg;                 // pointer reads (-angle): this angle puts it there
  return start + TURNS * 360 + mod(target - start, 360);
}

// The main run's speed: a quick rise (share `RISE` of the run, a sine-squared ramp) then a fall, nearly a
// friction's (a steeper one left the wheel crawling, all but still, for its last two seconds), as
// (1 - w)^DECAY. Its integral, normalised, is the share of the distance covered: closed form, no stepping.
const RISE = 0.07, DECAY = 1.6;
const NORM = RISE / 2 + (1 - RISE) / (DECAY + 1);
function covered(u: number): number {
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  if (u < RISE) return (u / 2 - (RISE / (2 * Math.PI)) * Math.sin((Math.PI * u) / RISE)) / NORM;
  const w = (u - RISE) / (1 - RISE);
  return (RISE / 2 + ((1 - RISE) * (1 - (1 - w) ** (DECAY + 1))) / (DECAY + 1)) / NORM;
}

/** The wheel's angle at `now` (room time, ms). */
export function wheelAngle(f: SpinFacts, now: number): number {
  const n = Math.max(1, f.n);
  const start = restAngle(n), end = finalAngle(f), over = overshoot(n);
  const t = now - f.spunAt;
  if (t <= 0) return start;
  if (t >= SPIN_MS) return end;
  if (t < WIND_MS) return start - WIND_DEG * (1 - Math.cos((Math.PI * t) / WIND_MS)) / 2;
  const runMs = SPIN_MS - WIND_MS - SETTLE_MS;
  const from = start - WIND_DEG, to = end + over;
  if (t < WIND_MS + runMs) return from + (to - from) * covered((t - WIND_MS) / runMs);
  const s = (t - WIND_MS - runMs) / SETTLE_MS;
  return end + over * (1 + Math.cos(Math.PI * s)) / 2;
}

/** Which slice the pointer is on at this angle. */
export function sliceAt(angle: number, n: number): number {
  const seg = 360 / Math.max(1, n);
  return Math.min(Math.max(1, n) - 1, Math.floor(mod(-angle, 360) / seg));
}

/** How many pegs have passed the pointer since rest (a peg sits on every slice boundary). */
export function pegsPassed(angle: number, n: number): number {
  const seg = 360 / Math.max(1, n);
  return Math.floor((angle - restAngle(n)) / seg + 0.5);
}

/** How far the pointer is pushed (deg, its tip toward the wheel's travel) by the peg coming up under it. Only
 *  when the wheel is slow enough to see it; at speed the screen kicks it on each peg instead. */
export const TILT_MAX = 16;
export function pointerPush(angle: number, n: number): number {
  const seg = 360 / Math.max(1, n);
  const reach = Math.min(0.16 * seg, 4.5);
  const gap = mod(-angle, seg);                                     // the next peg's distance from the tip
  return gap < reach ? TILT_MAX * (1 - gap / reach) : 0;
}

/** The wheel's speed at `now` (deg per second), for the pegs' pitch. */
export function wheelSpeed(f: SpinFacts, now: number): number {
  return Math.abs(wheelAngle(f, now + 8) - wheelAngle(f, now - 8)) / 0.016;
}

export type WheelPhase = 'spinning' | 'landed' | 'gone';
/** What the screens show: the spin, then the wheel landed (winner lit) until the hold ends, then the game's name. */
export function wheelPhase(spunAt: number, now: number): WheelPhase {
  if (now < spunAt + SPIN_MS) return 'spinning';
  return now < spunAt + SPIN_MS + WHEEL_HOLD_MS ? 'landed' : 'gone';
}
