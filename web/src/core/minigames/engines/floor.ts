// A room people walk about in, carrying and throwing things (theme-free): walls and furniture to go round, a drop
// with one bridge over it, things light enough to throw, things heavy enough to want two, and a thief that takes
// what is left lying about. Pure and settled by the clock in equal steps (`advance`), so the room and every screen
// work out the same picture from the same state. Versioned: a result says which rules made it.
import type { PlayerId } from '../../types';

export const FLOOR_VERSION = '1';
export interface Pt { x: number; y: number }
export interface Rect { x: number; y: number; w: number; h: number }
/** `top`: how far down the back wall comes. The drop runs from top to bottom at `pit.x`, `pit.w` wide; the bridge crosses it. */
export interface FloorPlan { w: number; h: number; top: number; solids: Rect[]; pit: { x: number; w: number }; bridge: { y: number; h: number }; hole: Pt }
export interface FloorParams {
  stepMs: number;
  /** Units a second; `alone` and `pair` multiply it while a heavy thing is carried by one, by two. */
  speed: number; alone: number; pair: number;
  /** How wide a walker is (from the middle), and how near a hand must be to a thing. */
  body: number; reach: number;
  /** A throw: how far it goes at a teammate and at nobody, how fast, how near its landing a catcher must be, and how
   *  far off the way you face a teammate may be (the cosine). */
  throwMax: number; toss: number; flight: number; catchR: number; cone: number;
  /** Dropped by a bump on the head: how long before you walk again. */
  bonkMs: number;
  /** The thief: how long a thing lies before it comes, its speed, who scares it, and its rest between visits. */
  lieMs: number; thief: number; scare: number; restMs: number;
}
export interface Walker { id: PlayerId; x: number; y: number; /** The way they push (length 0 to 1). */ dx: number; dy: number; /** The way they face. */ fx: number; fy: number; goal?: Pt; holds?: string; dazedUntil?: number; movedAt: number }
export interface Thing { id: string; what: string; kind: number; /** Which piece of its kind, for a game whose things come in pieces. */ piece?: number; heavy?: boolean; x: number; y: number; /** Who has hold of it. */ by: PlayerId[]; /** On the floor since. */ since?: number; fly?: { fx: number; fy: number; at: number; lands: number; from: PlayerId; to?: PlayerId } }
export interface Thief { x: number; y: number; after?: string; has?: string; flee?: boolean }
export type FloorEventKind = 'throw' | 'catch' | 'land' | 'lost' | 'bonk' | 'thief' | 'stolen' | 'shoo';
export interface FloorEvent { n: number; at: number; kind: FloorEventKind; x: number; y: number; who?: PlayerId }
export interface Floor { asOf: number; walkers: Walker[]; things: Thing[]; thief?: Thief; restUntil: number; events: FloorEvent[]; n: number; ids: number }
const KEEP = 8;

/** A stored floor loses empty lists: put them back. */
export function wholeFloor(f: Floor): Floor {
  return { ...f, restUntil: f.restUntil || 0, n: f.n || 0, ids: f.ids || 0, events: f.events || [], walkers: (f.walkers || []).map((w) => ({ ...w })), things: (f.things || []).map((t) => ({ ...t, by: t.by || [] })) };
}
/** Every time on the floor moved on by `ms` (the game was paused that long). */
export function shiftFloor(f0: Floor, ms: number): Floor {
  const f = wholeFloor(f0);
  return {
    ...f, asOf: f.asOf + ms, restUntil: f.restUntil + ms, events: f.events.map((e) => ({ ...e, at: e.at + ms })),
    walkers: f.walkers.map((w) => ({ ...w, movedAt: w.movedAt + ms, ...(w.dazedUntil ? { dazedUntil: w.dazedUntil + ms } : {}) })),
    things: f.things.map((t) => ({ ...t, ...(t.since != null ? { since: t.since + ms } : {}), ...(t.fly ? { fly: { ...t.fly, at: t.fly.at + ms, lands: t.fly.lands + ms } } : {}) })),
  };
}
export const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
/** How far a point is from a piece of furniture (0: on it). */
export const toRect = (p: Pt, r: Rect) => Math.hypot(Math.max(r.x - p.x, 0, p.x - r.x - r.w), Math.max(r.y - p.y, 0, p.y - r.y - r.h));
const inPit = (plan: FloorPlan, x: number, y: number, body = 0) => x > plan.pit.x - body && x < plan.pit.x + plan.pit.w + body && !(y > plan.bridge.y + 1 && y < plan.bridge.y + plan.bridge.h - 1);
/** How far back from the drop a walker is kept (times `body`): their whole picture stands on the bank. */
export const BANK = 1.4;
/** Which side of the drop: 0 the left, 1 the right. */
export const sideOf = (plan: FloorPlan, x: number): 0 | 1 => (x < plan.pit.x + plan.pit.w / 2 ? 0 : 1);
export function free(plan: FloorPlan, p: FloorParams, x: number, y: number): boolean {
  const b = p.body;
  if (x < b || x > plan.w - b || y < plan.top || y > plan.h - 0.5 || inPit(plan, x, y, b * BANK)) return false;
  return !plan.solids.some((r) => x > r.x - b && x < r.x + r.w + b && y > r.y - b * 0.5 && y < r.y + r.h + b);
}
/** The nearest free place to a point (a thing never lies inside a table, nobody is put down in the drop). */
export function nearestFree(plan: FloorPlan, p: FloorParams, at: Pt): Pt {
  if (free(plan, p, at.x, at.y)) return { x: at.x, y: at.y };
  for (let r = 1; r < 30; r++) for (let k = 0; k < 16; k++) {
    const x = at.x + Math.cos((k * Math.PI) / 8) * r, y = at.y + Math.sin((k * Math.PI) / 8) * r;
    if (free(plan, p, x, y)) return { x, y };
  }
  return { x: plan.pit.x / 2, y: plan.bridge.y + plan.bridge.h / 2 };
}
/** One stretch of walking, sliding along whatever is in the way; pushing at the drop near the bridge finds the bridge. */
function slide(plan: FloorPlan, p: FloorParams, from: Pt, dx: number, dy: number): Pt {
  let { x, y } = from;
  if (free(plan, p, x + dx, y + dy)) return { x: x + dx, y: y + dy };
  if (dx && free(plan, p, x + dx, y)) x += dx;
  else if (dy && free(plan, p, x, y + dy)) y += dy;
  else if (dx && inPit(plan, x + dx, y, p.body * BANK)) {
    const mid = plan.bridge.y + plan.bridge.h / 2, off = mid - y, step = Math.sign(off) * Math.min(Math.abs(off), Math.abs(dx) * 0.8);
    if (Math.abs(off) < plan.bridge.h && free(plan, p, x, y + step)) y += step;
  }
  return { x, y };
}
/** Where to head next on the way to `to`: straight there, or by the bridge when it is over the drop. */
export function headFor(plan: FloorPlan, from: Pt, to: Pt): Pt {
  const mid = plan.bridge.y + plan.bridge.h / 2, a = sideOf(plan, from.x), b = sideOf(plan, to.x);
  const edge = (s: number) => (s === 0 ? plan.pit.x - 4 : plan.pit.x + plan.pit.w + 4), over = from.x > plan.pit.x - 2 && from.x < plan.pit.x + plan.pit.w + 2;
  if (a === b && !over) return to;
  if (over) return { x: edge(b), y: mid };
  return Math.abs(from.y - mid) > 1.5 && Math.abs(from.x - edge(a)) > 1.5 ? { x: edge(a), y: mid } : Math.abs(from.y - mid) > 1.5 ? { x: from.x, y: mid } : { x: edge(b), y: mid };
}
/** Does the straight way from `a` to `b` go through any furniture (as far out as a walker is wide)? */
function blocked(plan: FloorPlan, p: FloorParams, a: Pt, b: Pt): boolean {
  const w = p.body;
  return plan.solids.some((r) => {
    let t0 = 0, t1 = 1;
    for (const [s, d, lo, hi] of [[a.x, b.x - a.x, r.x - w, r.x + r.w + w], [a.y, b.y - a.y, r.y - w * 0.5, r.y + r.h + w]]) {
      if (Math.abs(d) < 1e-9) { if (s <= lo || s >= hi) return false; continue; }
      const u = (lo - s) / d, v = (hi - s) / d;
      t0 = Math.max(t0, Math.min(u, v)); t1 = Math.min(t1, Math.max(u, v));
    }
    return t1 - t0 > 1e-6;
  });
}
/** The corners of the furniture one can walk round, and how far it is from each to each (worked out once a plan). */
const maps = new WeakMap<FloorPlan, { at: Pt[]; far: number[][] }>();
function corners(plan: FloorPlan, p: FloorParams) {
  const known = maps.get(plan);
  if (known) return known;
  const w = p.body, at = plan.solids.flatMap((r) => [r.x - w - 1, r.x + r.w + w + 1].flatMap((x) => [r.y - w * 0.5 - 1, r.y + r.h + w + 1].map((y) => ({ x, y })))).filter((c) => free(plan, p, c.x, c.y));
  const far = at.map((a) => at.map((b) => (sideOf(plan, a.x) === sideOf(plan, b.x) && !blocked(plan, p, a, b) ? dist(a, b) : Infinity)));
  for (let k = 0; k < at.length; k++) for (let i = 0; i < at.length; i++) for (let j = 0; j < at.length; j++) far[i][j] = Math.min(far[i][j], far[i][k] + far[k][j]);
  const map = { at, far };
  maps.set(plan, map);
  return map;
}
/** The next point on the shortest way to `to` round the furniture, on this side of the drop: `to` itself, or a corner. */
export function past(plan: FloorPlan, p: FloorParams, from: Pt, to: Pt): Pt {
  if (!blocked(plan, p, from, to)) return to;
  const { at, far } = corners(plan, p), side = sideOf(plan, from.x);
  const last = at.map((c) => (sideOf(plan, c.x) === side && !blocked(plan, p, c, to) ? dist(c, to) : Infinity));
  const ways = at.map((c, i) => ({ c, len: sideOf(plan, c.x) === side && !blocked(plan, p, from, c) ? dist(from, c) + Math.min(...last.map((d, j) => far[i][j] + d)) : Infinity })).filter((w) => w.len < Infinity).sort((a, b) => a.len - b.len);
  // (at a corner already: on to the next)
  return (ways.find((w) => dist(from, w.c) > 1.5 && w.len < ways[0].len + 2) || ways[0])?.c || to;
}
/** The way a walker wants to go from `at` (their push, or their way to where they are going). */
function wants(plan: FloorPlan, p: FloorParams, w: Walker, at: Pt): Pt {
  if (!w.goal) return { x: w.dx, y: w.dy };
  if (dist(at, w.goal) < 1) return { x: 0, y: 0 };
  const to = past(plan, p, at, headFor(plan, at, w.goal)), d = dist(at, to) || 1;
  return { x: (to.x - at.x) / d, y: (to.y - at.y) / d };
}
export const moving = (w: Walker) => !!w.goal || !!w.dx || !!w.dy;
/** Is anything on the floor on its way somewhere (the room wakes more often while it is)? */
export const stirring = (f: Floor) => !!f.thief || f.walkers.some(moving) || f.things.some((t) => t.fly);

const say = (f: Floor, kind: FloorEventKind, at: number, q: Pt, who?: PlayerId) => { f.n += 1; f.events = [...f.events, { n: f.n, at, kind, x: Math.round(q.x), y: Math.round(q.y), ...(who ? { who } : {}) }].slice(-KEEP); };

/** The floor brought up to `now`. */
export function advance(f0: Floor, now: number, plan: FloorPlan, p: FloorParams): Floor {
  const f = wholeFloor(f0);
  while (f.asOf + p.stepMs <= now) step(f, plan, p);
  return f;
}
function step(f: Floor, plan: FloorPlan, p: FloorParams): void {
  const t = f.asOf + p.stepMs, s = p.stepMs / 1000;
  f.asOf = t;
  const thing = (id?: string) => f.things.find((x) => x.id === id);
  for (const w of f.walkers) {
    if (thing(w.holds)?.heavy || (w.dazedUntil && t < w.dazedUntil)) continue;
    const d = wants(plan, p, w, w);
    if (!d.x && !d.y) { if (w.goal) delete w.goal; continue; }
    const q = slide(plan, p, w, d.x * p.speed * s, d.y * p.speed * s), len = Math.hypot(d.x, d.y);
    Object.assign(w, { x: q.x, y: q.y, fx: d.x / len, fy: d.y / len, movedAt: t });
  }
  // a heavy thing goes the way its carriers push between them: two who pull apart get nowhere
  for (const h of f.things.filter((x) => x.heavy && x.by.length)) {
    const crew = h.by.map((id) => f.walkers.find((w) => w.id === id)!).filter(Boolean), pushes = crew.map((w) => wants(plan, p, w, h));
    const k = (crew.length > 1 ? p.pair : p.alone) * p.speed * s, dx = pushes.reduce((n, d) => n + d.x, 0) / crew.length, dy = pushes.reduce((n, d) => n + d.y, 0) / crew.length;
    if (dx || dy) { const q = slide(plan, p, h, dx * k, dy * k); h.x = q.x; h.y = q.y; }
    crew.forEach((w, i) => {
      // one each end (one alone leaves the other end free), closer in where the end would be over the drop or in a table
      let off = 6;
      while (off > 0 && !free(plan, p, h.x + (i ? off : -off), h.y)) off -= 0.5;
      w.x = h.x + (i ? off : -off); w.y = h.y;
      const d = pushes[i];
      if (d.x || d.y) { const len = Math.hypot(d.x, d.y); w.fx = d.x / len; w.fy = d.y / len; w.movedAt = t; } else if (w.goal) delete w.goal;
    });
  }
  for (const x of [...f.things]) if (x.fly && x.fly.lands <= t) land(f, x, plan, p, t);
  thieve(f, plan, p, t, s);
}
function land(f: Floor, x: Thing, plan: FloorPlan, p: FloorParams, t: number): void {
  const near = f.walkers.filter((w) => w.id !== x.fly!.from && dist(w, x) <= p.catchR && !(w.dazedUntil && t < w.dazedUntil)).sort((a, b) => dist(a, x) - dist(b, x));
  const hands = near.find((w) => !w.holds);
  delete x.fly;
  if (hands) { hands.holds = x.id; x.by = [hands.id]; delete x.since; say(f, 'catch', t, x, hands.id); return; }
  if (near[0] && !f.things.find((y) => y.id === near[0].holds)?.heavy) { near[0].dazedUntil = t + p.bonkMs; say(f, 'bonk', t, near[0], near[0].id); }
  if (inPit(plan, x.x, x.y)) { f.things = f.things.filter((y) => y !== x); say(f, 'lost', t, x); return; }
  Object.assign(x, nearestFree(plan, p, x), { since: t });
  say(f, 'land', t, x);
}
function thieve(f: Floor, plan: FloorPlan, p: FloorParams, t: number, s: number): void {
  const lying = (x: Thing) => !x.by.length && !x.fly && !x.heavy && x.since != null;
  if (!f.thief) {
    const prey = t >= f.restUntil ? f.things.filter((x) => lying(x) && t - x.since! >= p.lieMs).sort((a, b) => a.since! - b.since!)[0] : undefined;
    if (prey) { f.thief = { x: plan.hole.x, y: plan.hole.y, after: prey.id }; say(f, 'thief', t, plan.hole); }
    return;
  }
  const th = f.thief = { ...f.thief }, has = f.things.find((x) => x.id === th.has), prey = f.things.find((x) => x.id === th.after && lying(x));
  const near = f.walkers.find((w) => dist(w, th) < p.scare);
  if (near && !th.flee && dist(th, plan.hole) > 4) {
    if (has) { Object.assign(has, nearestFree(plan, p, th), { since: t, by: [] }); delete th.has; }
    th.flee = true; say(f, 'shoo', t, th, near.id);
  }
  if (!th.has && !th.flee && !prey) th.flee = true;
  const to: Pt = th.has || th.flee ? plan.hole : prey!, d = dist(th, to), go = p.thief * s * (th.flee ? 1.6 : 1);
  if (d > go) { th.x += ((to.x - th.x) / d) * go; th.y += ((to.y - th.y) / d) * go; } else { th.x = to.x; th.y = to.y; }
  const mine = f.things.find((x) => x.id === th.has);
  if (mine) { mine.x = th.x; mine.y = th.y; }
  if (d > go) return;
  if (th.has || th.flee) {
    if (th.has) { f.things = f.things.filter((x) => x.id !== th.has); say(f, 'stolen', t, th); }
    delete f.thief; f.restUntil = t + p.restMs;
  } else if (prey) { th.has = prey.id; delete th.after; delete prey.since; }
}

// ---- what a hand does (each changes a floor made by `advance` or `wholeFloor`, never a stored one) ------------------

export const walkerOf = (f: Floor, id: PlayerId) => f.walkers.find((w) => w.id === id);
export const heldBy = (f: Floor, w?: Walker) => (w?.holds ? f.things.find((x) => x.id === w.holds) : undefined);
export const looseThings = (f: Floor) => f.things.filter((x) => !x.by.length && !x.fly && f.thief?.has !== x.id);
/** Put a new thing in someone's hands. */
export function give(f: Floor, w: Walker, what: string, kind: number, heavy = false): Thing {
  const x: Thing = { id: `t${f.ids++}`, what, kind, x: w.x, y: w.y, by: [w.id], ...(heavy ? { heavy } : {}) };
  f.things.push(x); w.holds = x.id;
  return x;
}
export function pick(w: Walker, x: Thing): void { x.by = [...x.by, w.id]; delete x.since; w.holds = x.id; }
/** A thing used up (fitted, loaded): out of every hand and off the floor. */
export function consume(f: Floor, x: Thing): void {
  for (const w of f.walkers) if (w.holds === x.id) delete w.holds;
  f.things = f.things.filter((y) => y !== x);
}
/** Let go: a heavy thing stays in the other carrier's hands, or goes down where it is. */
export function letGo(f: Floor, w: Walker, plan: FloorPlan, p: FloorParams): void {
  const x = heldBy(f, w);
  delete w.holds;
  if (!x) return;
  x.by = x.by.filter((id) => id !== w.id);
  Object.assign(w, nearestFree(plan, p, w));
  if (!x.by.length) Object.assign(x, nearestFree(plan, p, x), { since: f.asOf });
}
/** Who a throw would go to: the empty-handed teammate best in line with the way the thrower faces. */
export function catcher(f: Floor, w: Walker, p: FloorParams, to?: PlayerId): Walker | undefined {
  const line = (m: Walker) => ((m.x - w.x) * w.fx + (m.y - w.y) * w.fy) / (dist(m, w) || 1);
  const all = f.walkers.filter((m) => m !== w && !m.holds && dist(m, w) <= p.throwMax && dist(m, w) > p.catchR);
  return to ? all.find((m) => m.id === to) : all.filter((m) => line(m) >= p.cone).sort((a, b) => line(b) - dist(b, w) / 200 - line(a) + dist(a, w) / 200)[0];
}
export function toss(f: Floor, w: Walker, now: number, plan: FloorPlan, p: FloorParams, to?: PlayerId): void {
  const x = heldBy(f, w);
  if (!x || x.heavy) return;
  const m = catcher(f, w, p, to), clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
  const at = m ? { x: m.x, y: m.y } : { x: clamp(w.x + w.fx * p.toss, 2, plan.w - 2), y: clamp(w.y + w.fy * p.toss, plan.top, plan.h - 2) };
  delete w.holds;
  Object.assign(x, at, { by: [], fly: { fx: w.x, fy: w.y, at: now, lands: now + Math.max(250, (dist(at, w) / p.flight) * 1000), from: w.id, ...(m ? { to: m.id } : {}) } });
  say(f, 'throw', now, w, w.id);
}
/** Where a thing is drawn at `now`, and how high (a throw goes over in an arc). */
export function thingAt(x: Thing, now: number): Pt & { up: number } {
  if (!x.fly) return { x: x.x, y: x.y, up: 0 };
  const k = Math.max(0, Math.min(1, (now - x.fly.at) / (x.fly.lands - x.fly.at || 1)));
  return { x: x.fly.fx + (x.x - x.fly.fx) * k, y: x.fly.fy + (x.y - x.fly.fy) * k, up: Math.sin(k * Math.PI) * 12 };
}
