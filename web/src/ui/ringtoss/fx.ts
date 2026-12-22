// Ring Toss's effects, as sums: the snow, a ringer's flash, stars and twinkles, a miss's smoke and shards, a full
// set's confetti. Each is laid out once (seeded: the same on every screen) and then placed for a moment in time, so
// one canvas can draw them all in a frame (ui/ringtoss/FxCanvas.tsx) where hundreds of separately animated pieces
// used to be restyled and repainted. The timings and curves are the ones the scene has always had.
import { RING_COLORS } from './colors';
import { arcAt, arcFor } from '../../core/minigames/engines/projectile';
import { DEER_Z, H, HIGH, ringR, shadowOpacity, toScreen, tumble, visMs, W } from './scene';

/** A small seeded random stream (mulberry32): the same snow, confetti and shards on every render. Kept
 *  here, not core/rng.ts: that one's arithmetic differs a little, and the pictures would change. */
export function seeded(seed: number): () => number {
  let s = seed | 0;
  return () => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/** A colour lighter (amt > 0) or darker (amt < 0): the ring's shading. */
export function shade(hex: string, amt: number): string {
  const n = parseInt(hex.slice(1), 16);
  const ch = (v: number) => Math.round(amt > 0 ? v + (255 - v) * amt : v * (1 + amt));
  return `#${[n >> 16, (n >> 8) & 255, n & 255].map((v) => ch(v).toString(16).padStart(2, '0')).join('')}`;
}

// --- curves ---------------------------------------------------------------------------------------------------------

/** A CSS cubic-bezier timing curve: progress for a share of the time. */
export function bezier(x1: number, y1: number, x2: number, y2: number): (x: number) => number {
  const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
  const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
  const X = (t: number) => ((ax * t + bx) * t + cx) * t, Y = (t: number) => ((ay * t + by) * t + cy) * t;
  return (x) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let lo = 0, hi = 1, t = x;
    for (let i = 0; i < 14; i++) { const v = X(t); if (Math.abs(v - x) < 1e-4) break; if (v < x) lo = t; else hi = t; t = (lo + hi) / 2; }
    return Y(t);
  };
}
const linear = (x: number) => Math.min(1, Math.max(0, x));
export const easeOut = bezier(0, 0, 0.58, 1);
const easeInOut = bezier(0.42, 0, 0.58, 1);
const FLY = bezier(0.12, 0.8, 0.3, 1), BIT_UP = bezier(0.3, 0.6, 0.6, 1), BIT_DOWN = bezier(0.4, 0, 0.7, 0.4), CONF = bezier(0.3, 0.1, 0.7, 1);

/** A value through keyframes [share of the time, value], each stretch eased (as CSS eases between keyframes). */
function through(p: number, keys: [number, number][], ease: (x: number) => number = linear): number {
  if (p <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) {
    if (p <= keys[i][0]) { const [a, va] = keys[i - 1], [b, vb] = keys[i]; return va + (vb - va) * ease((p - a) / (b - a)); }
  }
  return keys[keys.length - 1][1];
}

// --- what a frame is made of ----------------------------------------------------------------------------------------

/** One thing to draw this frame, in the scene's own units (the canvas scales them). */
export type Mark =
  | { kind: 'dot'; x: number; y: number; r: number; alpha: number }                                   // a snowflake
  | { kind: 'glow'; x: number; y: number; r: number; alpha: number; tint: 'flash' | 'smoke' }           // a soft round light or cloud
  | { kind: 'poly'; x: number; y: number; pts: number[]; rot: number; sx: number; sy: number; alpha: number; fill: string; stroke: string; line: number }
  | { kind: 'rect'; x: number; y: number; w: number; h: number; rot: number; sy: number; alpha: number; fill: string }
  | { kind: 'ring'; x: number; y: number; rx: number; ry: number; rot: number; line: number; alpha: number; color: string; flat?: boolean }   // a ring in the air (`flat`: a trail's plain copy)
  | { kind: 'oval'; x: number; y: number; rx: number; ry: number; alpha: number; fill: string };                                                // its shadow on the snow

// --- snow -----------------------------------------------------------------------------------------------------------

export interface Flake { x: number; r: number; dur: number; delay: number; sway: number; alpha: number }
/** The scene's snow, always falling: small slow flakes far off, a few big quick ones close to. */
export function flakes(which: 'far' | 'near' | 'all' = 'all'): Flake[] {
  const lot = (n: number, seed: number, far: boolean) => {
    const rnd = seeded(seed);
    return Array.from({ length: n }, () => ({ x: rnd() * W, r: far ? 2 + rnd() * 2.5 : 4.5 + rnd() * 4, dur: (far ? 11 : 6.5) + rnd() * 6, delay: -rnd() * 17, sway: (rnd() - 0.5) * (far ? 90 : 170), alpha: far ? 0.75 : 0.9 }));
  };
  return [...(which === 'near' ? [] : lot(26, 7, true)), ...(which === 'far' ? [] : lot(12, 31, false))];
}
/** Where a flake is `t` seconds into the scene: down the height of it and back to the top, swaying out and in. */
export function flakeAt(f: Flake, t: number): Mark {
  const p = (((t - f.delay) / f.dur) % 1 + 1) % 1;
  return { kind: 'dot', x: f.x + f.sway * (1 - Math.abs(2 * p - 1)), y: -12 + 660 * p, r: f.r, alpha: f.alpha };
}

// --- a ringer: a flash, stars burst outward spinning, gold twinkles ---------------------------------------------------

const star = (R: number): number[] => Array.from({ length: 10 }, (_, i) => { const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? R * 0.48 : R; return [Math.cos(a) * rr, Math.sin(a) * rr]; }).flat();
/** A four-pointed twinkle, its sides drawn in (the curve of the old path, as a polygon). */
const twinkle = (R: number): number[] => {
  const pts: number[] = [];
  const corners = [[0, -R], [R, 0], [0, R], [-R, 0]];
  for (let c = 0; c < 4; c++) {
    const [x0, y0] = corners[c], [x1, y1] = corners[(c + 1) % 4];
    for (let k = 0; k < 6; k++) { const u = k / 6, v = 1 - u; pts.push(v * v * x0 + u * u * x1, v * v * y0 + u * u * y1); }   // a quadratic through the centre
  }
  return pts;
};

export const BURST_MS = 1300;
/** A ringer's burst at `at`, `ms` after it landed. */
export function burstAt(at: { sx: number; sy: number; k: number }, color: string, ms: number): Mark[] {
  const r = Math.max(ringR(at.k), 26) * 1.6, n = 12, out: Mark[] = [];
  const t = ms / 1000;
  if (t < 0.45) { const p = easeOut(t / 0.45); out.push({ kind: 'glow', x: at.sx, y: at.sy, r: r * 1.1 * (0.3 + 1.5 * p), alpha: 1 - p, tint: 'flash' }); }
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2 + (i % 2) * 0.2, d = r * (2.2 + (i % 3) * 0.5);
    const dx = Math.cos(a) * d, dy = Math.sin(a) * d * 0.8 - r * 0.4;
    const p = (t - (i % 3) * 0.025) / 1.2;
    if (p >= 1) continue;
    const q = Math.max(0, p);
    const along = through(q, [[0, 0], [0.55, 1], [1, 1.12]], FLY), drop = through(q, [[0, 0], [0.55, 0], [1, 26]], FLY);
    out.push({
      kind: 'poly', x: at.sx + dx * along, y: at.sy + dy * along + drop, pts: star(r * (0.3 + (i % 3) * 0.08)),
      rot: (i % 2 ? -1 : 1) * (t / 0.7) * Math.PI * 2, sx: through(q, [[0, 0.3], [0.55, 1], [1, 0.6]], FLY), sy: through(q, [[0, 0.3], [0.55, 1], [1, 0.6]], FLY),
      alpha: through(q, [[0, 1], [0.55, 1], [1, 0]], FLY), fill: color, stroke: '#fff', line: 2,
    });
  }
  for (let i = 0; i < 6; i++) {
    const p = (t - (0.08 + i * 0.045)) / 0.7;
    if (p <= 0 || p >= 1) continue;
    const a = (i / 6) * Math.PI * 2 + 0.5, d = r * (1.3 + (i % 2) * 0.9), s = through(p, [[0, 0.2], [0.4, 1.2], [1, 0.3]], easeInOut);
    out.push({ kind: 'poly', x: at.sx + Math.cos(a) * d, y: at.sy + Math.sin(a) * d * 0.8 - r * 0.3, pts: twinkle(r * 0.22), rot: 0, sx: s, sy: s, alpha: through(p, [[0, 0], [0.4, 1], [1, 0]], easeInOut), fill: '#ffe27a', stroke: '', line: 0 });
  }
  return out;
}

// --- a miss: a puff of snow dust, and the ring in pieces --------------------------------------------------------------

interface Bit { ox: number; oy: number; pts: number[]; rot0: number; squash: number; fill: string; stroke: string; line: number; dx: number; up: number; down: number; spin: number; dur: number; delay: number }
/** A missed ring shatters: its band snaps into 4 to 6 chunks (together the whole ring), each a curved slab with jagged
 *  broken ends, and a few splinters. Seeded by where it landed, so every ring breaks its own way, the same on every screen. */
export function shards(sx: number, sy: number, ring: number, color: string): Bit[] {
  const rnd = seeded((Math.round(sx * 7) * 73856093) ^ (Math.round(sy * 7) * 19349663));
  const r = Math.max(ring, 22), w = Math.max(5, r * 0.24), ro = r + w / 2, R = Math.max(ring, 32) * 1.4;   // R: how far they fly
  const pt = (rad: number, a: number, cx: number) => [rad * Math.cos(a) - cx, rad * Math.sin(a)];
  const slab = (span: number) => {
    const a0 = -span / 2, a1 = span / 2, cx = ro - w / 2, jag = (w / ro) * 0.9, pts: number[] = [];
    for (let k = 0; k <= 6; k++) pts.push(...pt(ro, a0 + (span * k) / 6, cx));
    for (const f of [0.3, 0.55, 0.8]) pts.push(...pt(ro - w * f, a1 + (rnd() - 0.5) * 2 * jag, cx));
    for (let k = 6; k >= 0; k--) pts.push(...pt(ro - w, a0 + (span * k) / 6, cx));
    for (const f of [0.8, 0.55, 0.3]) pts.push(...pt(ro - w * f, a0 + (rnd() - 0.5) * 2 * jag, cx));
    return pts;
  };
  const splinter = (len: number) => { const t = len * (0.25 + rnd() * 0.2); return [-len / 2, 0, -len * 0.1, -t, len * 0.15, -t * 0.4, len / 2, 0, len * 0.05, t * 0.7]; };
  const fly = (a: number, hard: number) => {
    const v = R * hard;
    return { dx: Math.cos(a) * v * 1.2, up: Math.min(-R * 0.3, (Math.sin(a) * 0.5 - 0.6) * v), down: r * (0.3 + rnd() * 0.8), spin: ((rnd() - 0.5) * 900 * Math.PI) / 180, dur: 700 + rnd() * 500, delay: 260 + rnd() * 60 };
  };
  const k = 4 + Math.floor(rnd() * 3), cuts = Array.from({ length: k }, () => 0.6 + rnd()), total = cuts.reduce((a, b) => a + b, 0);
  let at = rnd() * Math.PI * 2;
  const out: Bit[] = [];
  for (const c of cuts) {
    const span = (c / total) * Math.PI * 2 - 0.12, mid = at + span / 2 + 0.06;
    at += (c / total) * Math.PI * 2;
    const ox = Math.cos(mid) * (ro - w / 2), oy = Math.sin(mid) * (ro - w / 2) * 0.42;
    const f = fly(Math.atan2(oy, ox), 0.5 + rnd() * 0.9);
    out.push({ ox, oy, pts: slab(span), rot0: mid, squash: 0.5 + Math.abs(Math.cos(mid)) * 0.5, fill: shade(color, (rnd() - 0.5) * 0.4), stroke: shade(color, -0.45), line: 1.2, ...f });
  }
  const few = 4 + Math.floor(rnd() * 4);
  for (let i = 0; i < few; i++) {
    const a = rnd() * Math.PI * 2, ox = Math.cos(a) * ro * 0.9, oy = Math.sin(a) * ro * 0.38;
    const f = fly(a, 0.8 + rnd() * 1.1);
    out.push({ ox, oy, pts: splinter(w * (0.8 + rnd() * 1.2)), rot0: rnd() * Math.PI * 2, squash: 1, fill: shade(color, (rnd() - 0.5) * 0.6), stroke: shade(color, -0.45), line: 0.8, ...f });
  }
  return out;
}

export const PUFF_MS = 1600;
const BLOBS = [[-0.55, 0.05, 0.62], [0.5, 0.0, 0.66], [0, -0.2, 0.78], [-0.2, 0.25, 0.5], [0.3, 0.28, 0.52]];
/** A miss at (sx, sy), `ms` after it landed: the dust rises and thins, the pieces fly up and fall, spinning. */
export function puffAt(sx: number, sy: number, ring: number, bits: Bit[], ms: number): Mark[] {
  const r = Math.max(ring, 34) * 1.6, out: Mark[] = [];
  BLOBS.forEach(([x, y, s], i) => {
    const p = (ms - i * 30) / 1200;
    if (p <= 0 || p >= 1) return;
    const e = easeOut(p);
    out.push({ kind: 'glow', x: sx + x * r + x * r * 0.6 * e, y: sy + y * r * 0.5 - r * (0.5 + i * 0.12) * e, r: s * r * (0.35 + 1.25 * e), alpha: through(p, [[0, 0], [0.12, 1], [0.55, 0.85], [1, 0]], easeOut), tint: 'smoke' });
  });
  for (const b of bits) {
    const p = (ms - b.delay) / b.dur;
    if (p <= 0 || p >= 1) continue;
    const y = p <= 0.42 ? b.up * BIT_UP(p / 0.42) : b.up + (b.down - b.up) * BIT_DOWN((p - 0.42) / 0.58);
    const s = through(p, [[0, 0.8], [0.06, 1], [1, 0.7]]);
    out.push({ kind: 'poly', x: sx + b.ox + b.dx * p, y: sy + b.oy + y, pts: b.pts, rot: b.rot0 + b.spin * p, sx: s, sy: s * b.squash, alpha: through(p, [[0, 0], [0.06, 1], [0.72, 1], [1, 0]]), fill: b.fill, stroke: b.stroke, line: b.line });
  }
  return out;
}

// --- a full set: confetti the height of the scene ------------------------------------------------------------------------

interface Paper { x: number; w: number; dur: number; delay: number; sway: number; spin: number; fill: string }
export function papers(seed: number): Paper[] {
  const rnd = seeded(seed * 977 + 5);
  return Array.from({ length: 46 }, (_, i) => {
    const w = 9 + rnd() * 9, x = rnd() * W, dur = 1.5 + rnd() * 0.9, delay = rnd() * 0.35, sway = (rnd() - 0.5) * 220;
    return { x, w, dur, delay, sway, spin: ((rnd() - 0.5) * 1400 * Math.PI) / 180, fill: RING_COLORS[i % RING_COLORS.length] };
  });
}
export const CONFETTI_MS = 2800;
export function confettiAt(lot: Paper[], ms: number): Mark[] {
  const t = ms / 1000, out: Mark[] = [];
  for (const c of lot) {
    const p = (t - c.delay) / c.dur;
    if (p >= 1) continue;
    const q = Math.max(0, p), e = CONF(q), turn = (t / 1.2) % 1;
    out.push({ kind: 'rect', x: c.x + c.sway * e, y: -30 + 700 * e, w: c.w, h: c.w / 2, rot: c.spin * turn, sy: 1 - 0.75 * (1 - Math.abs(2 * turn - 1)), alpha: through(q, [[0, 1], [0.85, 1], [1, 0]], CONF), fill: c.fill });
  }
  return out;
}

// --- a ring in the air ----------------------------------------------------------------------------------------------

/** A ring's trail: how faint each copy is, and how far apart in time. Kept slight (Kevin, 2026-11-18: four strong
 *  copies per ring made a busy table's screen cluttered). */
export const TRAIL = [0.18, 0.08];
const TRAIL_GAP_MS = 30;

export interface Flying { n: number; x: number; z: number; ms: number; angle: number; pegId?: string | null }
/** A ring `since` ms into its flight: where it is, and what to draw of it. How a flight looks is engines/projectile
 *  (arcFor / arcAt: real gravity, quick out of the hand, a steep drop) plus a spin (scene.ts tumble); where it lands is
 *  the room's (`end`: a ringer's flight ends on its peg's tip). Past the reindeer it is `behind`: the ring alone, drawn
 *  under the reindeer. In front of it: its trail, its shadow on the snow, then the ring. */
export function flightAt(t: Flying, since: number, end: { x: number; z: number; h: number }, color: string): { behind: boolean; y: number; marks: Mark[] } {
  const dur = visMs(t), u = Math.min(1, Math.max(0, since / dur));
  const arc = arcFor(Math.hypot(end.x, end.z), end.h), f = arcAt(arc, u);
  const x = end.x * f.along, z = end.z * f.along, hh = f.h;
  const c = toScreen(x, z, hh), g = toScreen(x, z, 0);
  const tb = tumble(t.n, Math.max(0, since), t.angle), r = ringR(c.k), rad = (d: number) => (d * Math.PI) / 180;
  const ring: Mark = { kind: 'ring', x: c.sx, y: c.sy, rx: r, ry: r * tb.open, rot: rad(tb.deg), line: r * 0.22, alpha: 1, color };
  if (z > DEER_Z + 0.01) return { behind: true, y: c.sy, marks: [ring] };
  const marks: Mark[] = [];
  TRAIL.forEach((alpha, i) => {
    const ago = since - (i + 1) * TRAIL_GAP_MS;
    const pf = arcAt(arc, Math.max(0, ago) / dur), pz = end.z * pf.along;
    if (ago <= 0 || u >= 1 || pz > DEER_Z + 0.01) return;
    const pc = toScreen(end.x * pf.along, pz, pf.h), pt = tumble(t.n, ago, t.angle), pr = ringR(pc.k);
    marks.push({ kind: 'ring', x: pc.sx, y: pc.sy, rx: pr, ry: pr * pt.open, rot: rad(pt.deg), line: pr * 0.2, alpha, color, flat: true });
  });
  const lift = Math.min(1, hh / HIGH), gr = ringR(g.k);
  marks.push({ kind: 'oval', x: g.sx, y: g.sy, rx: gr * 0.9 * (1 - 0.6 * lift), ry: gr * 0.3 * (1 - 0.6 * lift), alpha: shadowOpacity(z, hh), fill: '#1d2a3a' });
  marks.push(ring);
  return { behind: false, y: c.sy, marks };
}

export { H, W };
