// A snowboard cross course, built from a seed: the same seed is the same hill on the server and on every screen,
// so a course is never stored. It is an ordered run of pieces, laid out as the sport lays them out: a steep start
// into small rollers, then banked turns alternating with straights that carry a feature (a roller pack, a
// step-up, a step-down, a double, a table-top), the features growing down the hill, the biggest kicker last,
// then the run to the line. Pure: no DOM, no clock.
import { rng } from '../../rng';
import type { Rng } from '../../rng';

export type Feature = 'none' | 'rollers' | 'stepup' | 'stepdown' | 'double' | 'table' | 'kicker';
/** `curve`: radians a metre, positive turns right. `bank`: 0 (flat) to 1 (a full berm). `slope`: radians downhill. */
export interface Piece { len: number; curve: number; bank: number; slope: number; feature: Feature; size: number }
/** A jump: where its lip is, how big (1 to 3), and how long its ramp and its landing are. */
export interface Jump { at: number; size: number; kind: Feature; up: number; down: number; height: number }
export interface Course {
  seed: number; pieces: Piece[]; starts: number[]; length: number;
  /** Half the width of the groomed snow, in metres. */
  half: number; jumps: Jump[]; rollers: { from: number; to: number }[];
}

export const COURSE_VERSION = '1';
/** Half the course's width; past it the snow is soft. */
export const HALF_WIDTH = 9;
/** A turn's curve eases in and out over this many metres, so nothing snaps. */
const EASE_M = 10;
/** The bands a course must fall in (`validCourse`). */
export const LENGTH_BAND: [number, number] = [820, 1180];
const JUMP_KINDS: Feature[] = ['stepup', 'stepdown', 'double', 'table'];

const between = (r: Rng, a: number, b: number) => a + (b - a) * r();
const round1 = (n: number) => Math.round(n * 10) / 10;

function jumpOf(kind: Feature, size: number, at: number): Jump {
  const height = kind === 'stepdown' ? 0.5 + 0.25 * size : 0.7 + 0.45 * size;
  return { at, size, kind, up: kind === 'stepdown' ? 6 : 9 + 2 * size, down: kind === 'table' ? 20 + 6 * size : 14 + 6 * size, height };
}

/** The pieces of the course for `seed`, before it is checked. */
function build(seed: number): Course {
  const r = rng(seed ^ 0x51ce);
  const pieces: Piece[] = [];
  // the start: steep, straight, into small rollers
  pieces.push({ len: 34, curve: 0, bank: 0, slope: 0.36, feature: 'none', size: 0 });
  pieces.push({ len: 46, curve: 0, bank: 0, slope: 0.24, feature: 'rollers', size: 1 });
  const sections = 6 + Math.floor(r() * 3);                       // 6 to 8 turns
  let dir = r() < 0.5 ? 1 : -1;
  let lastKind: Feature = 'none';
  for (let i = 0; i < sections; i++) {
    // a banked turn: 45 to 95 degrees round, on a radius a carve can hold
    const radius = between(r, 30, 48), angle = between(r, 1.0, 1.85);
    pieces.push({ len: round1(radius * angle), curve: dir / radius, bank: round1(between(r, 0.55, 1)), slope: round1(between(r, 0.15, 0.2) * 100) / 100, feature: 'none', size: 0 });
    dir = r() < 0.78 ? -dir : dir;                                // mostly left, right, left; now and then the same again
    // a straight with a feature; they grow down the hill, and the last is the big kicker
    const last = i === sections - 1;
    const size = last ? 3 : 1 + Math.min(2, Math.floor((i / Math.max(1, sections - 1)) * 2.4 + r() * 0.6));
    let feature: Feature = last ? 'kicker' : r() < 0.3 ? 'rollers' : JUMP_KINDS[Math.floor(r() * JUMP_KINDS.length)];
    if (feature === lastKind && feature !== 'kicker') feature = feature === 'rollers' ? 'double' : 'rollers';   // never the same twice running
    lastKind = feature;
    pieces.push({ len: round1(between(r, 62, 88) + (last ? 14 : 0)), curve: 0, bank: 0, slope: round1(between(r, 0.2, 0.27) * 100) / 100, feature, size: feature === 'rollers' ? 1 : size });
  }
  // the run to the line
  pieces.push({ len: 46, curve: 0, bank: 0, slope: 0.17, feature: 'none', size: 0 });

  const starts: number[] = [];
  let length = 0;
  for (const p of pieces) { starts.push(length); length += p.len; }
  const jumps: Jump[] = [], rollers: { from: number; to: number }[] = [];
  pieces.forEach((p, i) => {
    if (p.feature === 'rollers') rollers.push({ from: starts[i] + 8, to: starts[i] + p.len - 10 });
    else if (p.feature !== 'none') jumps.push(jumpOf(p.feature, p.size, round1(starts[i] + p.len * 0.5)));
  });
  return { seed, pieces, starts, length: round1(length), half: HALF_WIDTH, jumps, rollers };
}

/** Why a course is not fit to race, or null. */
export function courseFault(c: Course): string | null {
  if (c.length < LENGTH_BAND[0] || c.length > LENGTH_BAND[1]) return `length ${c.length}`;
  if (c.pieces[0].curve !== 0 || c.pieces[c.pieces.length - 1].curve !== 0) return 'the start and the finish are straight';
  if (c.jumps.length < 3) return 'too few jumps';
  if (c.jumps[c.jumps.length - 1].kind !== 'kicker') return 'the kicker is last';
  for (let i = 1; i < c.jumps.length; i++) if (c.jumps[i].size < c.jumps[i - 1].size - 1) return 'the features grow down the hill';
  for (const j of c.jumps) {
    const i = pieceAt(c, j.at);
    if (c.pieces[i].curve !== 0) return 'a jump in a turn';
    if (j.at - j.up - c.starts[i] < 18) return 'a jump straight out of a turn';
    if (c.starts[i] + c.pieces[i].len - (j.at + j.down) < 2) return 'a landing in a turn';
  }
  // the hill never bends back on itself: the sum of the turns stays within a half circle either way
  let heading = 0;
  for (const p of c.pieces) { heading += p.curve * p.len; if (Math.abs(heading) > 2.6) return 'the hill turns back on itself'; }
  let same = 0;
  for (let i = 0, was = 0; i < c.pieces.length; i++) {
    const d = Math.sign(c.pieces[i].curve);
    if (!d) continue;
    same = d === was ? same + 1 : 0; was = d;
    if (same >= 2) return 'three turns the same way';
  }
  return null;
}

const made = new Map<number, Course>();
/** The course for a seed. A seed whose course breaks a rule takes the next one (so every seed has a course). */
export function courseOf(seed: number): Course {
  const key = Math.floor(Math.abs(seed)) % 0x7fffffff;
  const hit = made.get(key);
  if (hit) return hit;
  let c = build(key);
  for (let n = 1; courseFault(c) && n < 200; n++) c = { ...build(key + n * 7919), seed: key };
  if (made.size > 64) made.clear();
  made.set(key, c);
  return c;
}

/** The piece that holds distance `s`. */
export function pieceAt(c: Course, s: number): number {
  let i = 0;
  while (i < c.pieces.length - 1 && s >= c.starts[i + 1]) i++;
  return i;
}
const smooth = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
/** The hill at `s`: how it curves (eased in and out of a turn), how it is banked, how steep. */
export function hillAt(c: Course, s: number): { curve: number; bank: number; slope: number; piece: number } {
  const i = pieceAt(c, Math.max(0, s)), p = c.pieces[i];
  const into = s - c.starts[i], left = c.starts[i] + p.len - s;
  const k = p.curve ? Math.min(smooth(into / EASE_M), smooth(left / EASE_M)) : 0;
  return { curve: p.curve * k, bank: p.bank * k, slope: p.slope, piece: i };
}

/** How far the snow is built up at `s`, in metres above the plain slope: the rollers, a jump's ramp and its landing. */
export function featureHeight(c: Course, s: number): number {
  for (const j of c.jumps) {
    if (s < j.at - j.up || s > j.at + j.down) continue;
    if (s <= j.at) return j.height * smooth((s - (j.at - j.up)) / j.up);
    const t = (s - j.at) / j.down;
    if (j.kind === 'table') return t < 0.45 ? j.height : j.height * (1 - smooth((t - 0.45) / 0.55));
    if (j.kind === 'double') return t < 0.12 ? j.height * (1 - t / 0.12) * 0.4 : t < 0.5 ? j.height * 0.75 * smooth((t - 0.12) / 0.38) : j.height * 0.75 * (1 - smooth((t - 0.5) / 0.5));
    if (j.kind === 'stepup') return j.height * (0.55 + 0.45 * (1 - smooth(t))) * (1 - smooth((t - 0.5) / 0.5));
    return j.height * 0.5 * (1 - smooth(t * 1.6));               // a kicker and a step-down fall away
  }
  for (const k of c.rollers) if (s >= k.from && s <= k.to) return 0.55 * Math.sin(((s - k.from) / 9) * Math.PI) ** 2;
  return 0;
}
/** Is `s` in a roller pack? */
export const inRollers = (c: Course, s: number) => c.rollers.some((k) => s >= k.from && s <= k.to);
/** The jump whose lip is nearest `s` (ahead or just behind), or -1. */
export function jumpNear(c: Course, s: number): number {
  let best = -1, d = Infinity;
  c.jumps.forEach((j, i) => { const k = Math.abs(j.at - s); if (k < d) { d = k; best = i; } });
  return best;
}

/** The course's middle line on a map, looking down: where `s` is, and which way the hill runs there (for a picture). */
export function lineOf(c: Course, step = 4): { s: number; px: number; pz: number; dir: number; drop: number }[] {
  const out: { s: number; px: number; pz: number; dir: number; drop: number }[] = [];
  let px = 0, pz = 0, dir = 0, drop = 0;
  for (let s = 0; s <= c.length + 60; s += step) {
    out.push({ s, px, pz, dir, drop });
    const h = hillAt(c, Math.min(s, c.length - 0.01));
    const flat = Math.cos(h.slope) * step;
    dir += h.curve * step;
    px += Math.sin(dir) * flat; pz -= Math.cos(dir) * flat; drop += Math.sin(h.slope) * step;
  }
  return out;
}
