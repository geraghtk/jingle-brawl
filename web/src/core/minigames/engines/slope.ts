// The slope engine: two to four riders down a course (snowcross/course.ts), settled in fixed steps and brought up to "now"
// lazily, on every action, deadline and view (as engines/paths.ts does). A rider is a distance along the course, a
// sideways offset and an angle to the course. Steering is a level, -3 to 3, and it is a lean across the course, not
// a turn of the board: the board follows the hill by itself, a turn carries a rider outward, and leaning in holds the
// line (so a press that arrives late costs a little line, never the race). 1 and 2 carve; 3 is oversteer: the
// sharpest lean, and the board skids and loses speed. A jump pops by how near its lip the button was pressed.
// Nothing here is random: one course and one run of presses is one race. Pure: no DOM, no clock.
import { featureHeight, hillAt, inRollers } from '../snowcross/course';
import type { Course } from '../snowcross/course';

export interface SlopeParams {
  version: string;
  stepMs: number;
  gravity: number;            // m/s2 down the fall line, before the slope's sine
  friction: number;           // m/s2 the snow always takes
  drag: number;               // air: times speed squared
  startSpeed: number;
  minSpeed: number;           // nobody stops on the hill, however badly it goes
  lean: [number, number, number];   // the angle across the course at steer levels 1, 2 and 3, in radians
  leanRate: number;           // how fast the board comes round to it, rad/s
  airTurn: number;            // how much of that is left in the air
  drift: number;              // how hard a turn carries a rider outward (times speed squared times the curve)
  bankHelp: number;           // how much of that a full bank takes away
  back: number;               // m/s the soft snow eases a rider back toward the course
  scrub: number;              // share of speed a second lost at level 3
  wide: number;               // an angle to the course past this scrubs too
  wideScrub: number;
  maxAngle: number;
  softSnow: number;           // share of speed a second lost off the groomed snow
  fence: number;              // metres past the edge where the netting is
  rollerScrub: number;        // share a second lost in the rollers when crossed crooked
  draftFrom: number; draftTo: number; draftWide: number; draft: number;   // the slipstream: metres behind, metres aside, m/s2
  bumpLong: number; bumpWide: number;
  airGravity: number;
  lift: number; liftSize: number;       // what a jump throws you up by itself
  pop: number; popSize: number;         // what a perfect pop adds
  popSpeed: number;                     // m/s a perfect pop adds along the hill, by the jump's size
  popWindowMs: number;                  // either side of the lip
  perfectMs: number;                    // this near the lip is perfect
  lockMs: number;                       // after a press that was nowhere near a jump
  flat: number;                         // share of speed lost landing a jump that was not popped
  crooked: number;                      // share lost landing across the hill
}
export const DEFAULT_SLOPE: SlopeParams = {
  version: '1', stepMs: 50,
  gravity: 9.8, friction: 0.45, drag: 0.0046, startSpeed: 4, minSpeed: 6,
  lean: [0.16, 0.32, 0.55], leanRate: 1.9, airTurn: 0.3, drift: 0.6, bankHelp: 0.5, back: 1.6,
  scrub: 0.3, wide: 0.4, wideScrub: 0.9, maxAngle: 1.15,
  softSnow: 0.9, fence: 4, rollerScrub: 0.35,
  draftFrom: 3, draftTo: 16, draftWide: 2.6, draft: 1.1,
  bumpLong: 2.2, bumpWide: 1.3,
  airGravity: 13, lift: 2.4, liftSize: 0.8, pop: 2.2, popSize: 0.9, popSpeed: 0.7,
  popWindowMs: 450, perfectMs: 70, lockMs: 700, flat: 0.12, crooked: 0.2,
};

/** How a press of Jump went: `q` is 0 (nothing) to 1 (perfect). */
export type PopGrade = 'perfect' | 'good' | 'early' | 'late' | 'miss';
export interface Rider {
  s: number; x: number; th: number; v: number; steer: number;
  /** In the air: height above the plain slope, and the speed upward. */
  z?: number; vz?: number;
  /** A press made before the lip, waiting for take-off: the jump and how good. */
  pop?: { j: number; q: number };
  /** The last jump this rider pressed for or left the ground at (one press a jump). */
  tried?: number;
  /** How good the pop of the jump now in the air was. */
  air?: number;
  lockUntil?: number;
  /** When they crossed the line. */
  done?: number;
}
export type SlopeEventKind = 'pop' | 'takeoff' | 'land' | 'bump' | 'finish' | 'off';
export interface SlopeEvent { n: number; at: number; kind: SlopeEventKind; who: number; q?: number; grade?: PopGrade }
/** `r` is two to four riders; a rider is known everywhere by their index in it. */
export interface Race { asOf: number; r: Rider[]; events: SlopeEvent[]; n: number }

/** Events kept for each rider in the race. */
const EVENTS_EACH = 6;
/** Where the riders start across the course, by how many there are. */
const GATES: Record<number, number[]> = { 2: [-2.5, 2.5], 3: [-4, 0, 4], 4: [-6, -2, 2, 6] };
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
export const clampLevel = (n: unknown) => clamp(Math.round(Number(n) || 0), -3, 3);

export function newRace(now: number, p: SlopeParams = DEFAULT_SLOPE, n = 2): Race {
  const rider = (x: number): Rider => ({ s: 0, x, th: 0, v: p.startSpeed, steer: 0 });
  return { asOf: now, r: GATES[clamp(Math.round(n) || 2, 2, 4)].map(rider), events: [], n: 0 };
}
/** Stored state loses empty lists, zeros may come back missing and a list may come back keyed by index: put them back. */
export function wholeRace(raw: Race): Race {
  const riders: Rider[] = Array.isArray(raw.r) ? raw.r : Object.values(raw.r || {});
  const rider = (r: Rider): Rider => ({ ...r, s: r.s || 0, x: r.x || 0, th: r.th || 0, v: r.v || 0, steer: r.steer || 0 });
  return { asOf: raw.asOf || 0, r: riders.map(rider), events: raw.events || [], n: raw.n || 0 };
}
/** The host paused for `ms`: every time in the race, moved on. */
export function shiftRace(raw: Race, ms: number): Race {
  const race = wholeRace(raw);
  const rider = (r: Rider): Rider => ({ ...r, ...(r.lockUntil ? { lockUntil: r.lockUntil + ms } : {}), ...(r.done ? { done: r.done + ms } : {}) });
  return { ...race, asOf: race.asOf + ms, r: race.r.map(rider), events: race.events.map((e) => ({ ...e, at: e.at + ms })) };
}

function say(race: Race, e: Omit<SlopeEvent, 'n'>) {
  race.n += 1;
  race.events = [...race.events, { ...e, n: race.n }].slice(-EVENTS_EACH * race.r.length);
}
/** The angle across the course a steer level asks for. */
export const leanOf = (level: number, p: SlopeParams) => (level ? Math.sign(level) * p.lean[Math.min(3, Math.abs(level)) - 1] : 0);
const toward = (from: number, to: number, most: number) => from + clamp(to - from, -most, most);
export const inAir = (r: Rider) => r.z != null;
export const gradeOf = (q: number, early: boolean, p: SlopeParams): PopGrade =>
  (q <= 0 ? 'miss' : q >= 1 - (p.perfectMs / p.popWindowMs) * 0.999 ? 'perfect' : q >= 0.5 ? 'good' : early ? 'early' : 'late');

/** One rider, one step. `before` is every rider as the step began: the others are read from it, for the slipstream only. */
function stepRider(race: Race, i: number, before: Rider[], dt: number, at: number, c: Course, p: SlopeParams) {
  const r = race.r[i];
  const hill = hillAt(c, Math.min(r.s, c.length - 0.01));
  const over = r.s >= c.length;
  const was = r.s, wasX = r.x;
  if (inAir(r)) {
    // in the air: no snow to push on, a little steering, and the hill keeps falling away underneath
    r.th = toward(r.th, leanOf(r.steer, p), p.leanRate * p.airTurn * dt);
    r.vz = (r.vz || 0) - p.airGravity * dt;
    r.z = (r.z || 0) + r.vz * dt;
    r.v += p.gravity * Math.sin(hill.slope) * 0.35 * dt;
  } else {
    let a = over ? -6 : p.gravity * Math.sin(hill.slope) - p.friction - p.drag * r.v * r.v;
    let lose = 0;
    if (Math.abs(r.steer) >= 3) lose += p.scrub;
    if (Math.abs(r.th) > p.wide) lose += p.wideScrub * (Math.abs(r.th) - p.wide);
    if (Math.abs(r.x) > c.half) lose += p.softSnow;
    if (inRollers(c, r.s) && Math.abs(r.th) > 0.25) lose += p.rollerScrub;
    // the slipstream: close behind another rider, in their line (one tow, however many are ahead)
    const towed = (other: Rider, k: number) => {
      const gap = other.s - r.s;
      return k !== i && gap >= p.draftFrom && gap <= p.draftTo && Math.abs(other.x - r.x) <= p.draftWide && !other.done;
    };
    if (!over && before.some(towed)) a += p.draft;
    r.v = Math.max(over ? 0 : p.minSpeed, (r.v + a * dt) * (1 - lose * dt));
    r.th = toward(r.th, leanOf(r.steer, p), p.leanRate * dt);
  }
  const ds = (r.v * Math.cos(r.th) * dt) / clamp(1 - hill.curve * r.x, 0.6, 1.6);
  r.th = clamp(r.th, -p.maxAngle, p.maxAngle);
  r.s += ds;
  r.x += r.v * Math.sin(r.th) * dt;
  // a turn carries a rider outward, less on a bank
  if (!inAir(r)) r.x -= hill.curve * r.v * r.v * p.drift * (1 - hill.bank * p.bankHelp) * dt;
  // past the edge the soft snow turns the board back; the netting is as far as anyone goes
  if (Math.abs(r.x) > c.half) {
    if (Math.abs(wasX) <= c.half) say(race, { at, kind: 'off', who: i });
    r.x -= Math.sign(r.x) * p.back * dt;
    if (Math.abs(r.x) > c.half + p.fence) r.x = Math.sign(r.x) * (c.half + p.fence);
  }
  // a lip crossed on the snow: off the ground, higher and further for a good pop
  if (!inAir(r)) {
    const j = c.jumps.findIndex((k) => was < k.at && r.s >= k.at);
    if (j >= 0) {
      const jump = c.jumps[j];
      const q = r.pop && r.pop.j === j ? r.pop.q : 0;
      r.z = jump.height;
      r.vz = p.lift + p.liftSize * jump.size + q * (p.pop + p.popSize * jump.size);
      r.v += q * p.popSpeed * jump.size;
      r.air = q; r.tried = Math.max(r.tried ?? -1, j);
      delete r.pop;
      say(race, { at, kind: 'takeoff', who: i, q });
    }
  } else if ((r.z || 0) <= featureHeight(c, r.s) && (r.vz || 0) < 0) {
    // down again: a jump that was not popped lands flat, and landing across the hill costs more
    const q = r.air || 0;
    r.v *= 1 - p.flat * (1 - q) - (Math.abs(r.th) > 0.5 ? p.crooked : 0);
    delete r.z; delete r.vz; delete r.air;
    say(race, { at, kind: 'land', who: i, q });
  }
  if (!r.done && r.s >= c.length) {
    // (when in the step the line was crossed, so two in one step are still told apart)
    r.done = Math.round(at - (ds > 0 ? ((r.s - c.length) / ds) * dt * 1000 : 0));
    say(race, { at: r.done, kind: 'finish', who: i });
  }
}

function step(race: Race, dt: number, at: number, c: Course, p: SlopeParams) {
  const before = race.r.map((r) => ({ ...r }));
  for (let i = 0; i < race.r.length; i++) stepRider(race, i, before, dt, at, c, p);
  // side by side on the snow: they push apart, and nobody loses speed (every pair, in index order)
  for (let i = 0; i < race.r.length; i++) for (let j = i + 1; j < race.r.length; j++) bump(race, i, j, at, p);
}

function bump(race: Race, i: number, j: number, at: number, p: SlopeParams) {
  const a = race.r[i], b = race.r[j];
  if (!inAir(a) && !inAir(b) && !a.done && !b.done && Math.abs(a.s - b.s) < p.bumpLong && Math.abs(a.x - b.x) < p.bumpWide) {
    const side = a.x === b.x ? -1 : Math.sign(a.x - b.x), push = (p.bumpWide - Math.abs(a.x - b.x)) / 2 + 0.05;
    a.x += side * push; b.x -= side * push;
    a.th = clamp(a.th + side * 0.06, -p.maxAngle, p.maxAngle); b.th = clamp(b.th - side * 0.06, -p.maxAngle, p.maxAngle);
    const last = race.events[race.events.length - 1];
    if (!(last && last.kind === 'bump' && at - last.at < 600)) say(race, { at, kind: 'bump', who: a.s >= b.s ? j : i });
  }
}

/** The race brought up to `now`, in whole steps (what is left over waits for the next call). */
export function advance(raw: Race, now: number, c: Course, p: SlopeParams = DEFAULT_SLOPE): Race {
  const race = wholeRace(raw);
  race.r = race.r.map((r) => ({ ...r }));
  for (let turns = 0; turns < 6000 && race.asOf + p.stepMs <= now; turns++) {
    race.asOf += p.stepMs;
    step(race, p.stepMs / 1000, race.asOf, c, p);
  }
  return race;
}

/** Set a rider's steer level (the race is brought up to `now` first by the caller). */
export function steer(race: Race, i: number, level: number): Race {
  const r = [...race.r];
  r[i] = { ...r[i], steer: clampLevel(level) };
  return { ...race, r };
}

/** How long until rider `i` reaches the lip of jump `j` at the speed they have, in ms (negative: past it). `now` is
 *  later than the race's last step by up to a step: the rider is put where they are by then. */
export function msToLip(race: Race, i: number, j: number, now: number, c: Course): number {
  const r = race.r[i], along = Math.max(1, r.v * Math.cos(r.th));
  const s = r.s + (along * Math.max(0, now - race.asOf)) / 1000;
  return ((c.jumps[j].at - s) / along) * 1000;
}
/** The jump a press now would be for: the next lip ahead, or the one just left while still going up. */
export function jumpFor(race: Race, i: number, c: Course): number {
  const r = race.r[i];
  if (inAir(r) && (r.vz || 0) > 0 && r.tried != null) return r.tried;
  return c.jumps.findIndex((k) => k.at > r.s);
}
export const canPop = (race: Race, i: number, now: number) => { const r = race.r[i]; return !r.done && !(r.lockUntil && now < r.lockUntil); };

/** A press of Jump. Near a lip that has not been pressed for: it counts, by how near. Anywhere else: nothing, and
 *  a short wait before the next press. */
export function pop(raw: Race, i: number, now: number, c: Course, p: SlopeParams = DEFAULT_SLOPE): Race {
  const race: Race = { ...raw, r: raw.r.map((r) => ({ ...r })) };
  const r = race.r[i];
  const j = jumpFor(race, i, c);
  // (past the lip and still going up it can still be pressed, once; a jump already pressed for is not pressed twice)
  const late = inAir(r) && j === r.tried;
  const used = late ? (r.air || 0) > 0 : r.pop?.j === j;
  const off = j >= 0 ? Math.abs(msToLip(race, i, j, now, c)) : Infinity;
  if (j < 0 || used || off > p.popWindowMs) {
    r.lockUntil = now + p.lockMs;
    say(race, { at: now, kind: 'pop', who: i, q: 0, grade: 'miss' });
    return race;
  }
  const q = off <= p.perfectMs ? 1 : Math.max(0.05, 1 - (off - p.perfectMs) / (p.popWindowMs - p.perfectMs));
  const jump = c.jumps[j];
  if (late) {
    // just past the lip and still going up: it still counts, for what it is worth
    r.vz = (r.vz || 0) + q * (p.pop + p.popSize * jump.size);
    r.v += q * p.popSpeed * jump.size;
    r.air = q;
  } else {
    r.pop = { j, q };
  }
  say(race, { at: now, kind: 'pop', who: i, q, grade: gradeOf(q, !late, p) });
  return race;
}

/** A rider between two steps, for a picture: where they are `now`, a little past the race's last step. */
export function riderAt(race: Race, i: number, now: number, c: Course): Rider {
  const r = race.r[i], dt = clamp((now - race.asOf) / 1000, 0, 0.25);
  if (!dt) return r;
  const hill = hillAt(c, Math.min(r.s, c.length - 0.01));
  const out: Rider = { ...r, s: r.s + (r.v * Math.cos(r.th) * dt) / clamp(1 - hill.curve * r.x, 0.6, 1.6), x: r.x + r.v * Math.sin(r.th) * dt };
  if (inAir(r)) out.z = Math.max(0, (r.z || 0) + (r.vz || 0) * dt);
  return out;
}
/** Below zero when rider `a` is ahead of rider `b`, zero when exactly level: a finisher before anyone still
 *  riding, then the earlier time, then the distance. */
function ahead(a: Rider, b: Rider): number {
  if (a.done && b.done) return a.done - b.done;
  if (a.done || b.done) return a.done ? -1 : 1;
  return b.s - a.s;
}
/** Every rider's index, best first; riders exactly level stay in index order. */
export function standing(race: Race): number[] {
  return race.r.map((_, i) => i).sort((i, j) => ahead(race.r[i], race.r[j]) || i - j);
}
/** Rider `i`'s place, from 1; riders exactly level share the better place. */
export function placeOf(race: Race, i: number): number {
  return 1 + race.r.filter((other) => ahead(other, race.r[i]) < 0).length;
}
/** Who is ahead, or null when the front two are level: a finisher before anyone still riding, then the earlier
 *  time, then the distance. */
export function leader(race: Race): number | null {
  const [i, j] = standing(race), a = race.r[i], b = race.r[j];
  if (a.done) return b.done === a.done ? null : i;
  return Math.abs(a.s - b.s) < 1e-6 ? null : i;
}
