// Elf Snowball Chaos as a screen receives it (towerproto.ts publicView / projectForPlayer), and where things are
// drawn: the village street the toys walk, and the footpath either side of it the two teams run on, in one fixed
// picture (`FIELD`, the map's own units); and how a push on a phone's thumb pad becomes a run along that street
// (`steerTo`). Everything is public: both teams' presents, every toy and defender. A view drops empty lists and maps,
// so a screen reads it through `protoView`. No DOM, and nothing from the screens.
import { alongOf, forkAt, gapOf, wholePaths } from '../engines/paths';
import type { PathField, PathFork, PathParams, PathUnit, Shooter } from '../engines/paths';
import { VILLAGE_MAPS } from './maps';

export interface ProtoTeamView { teamId: 'A' | 'B'; captainId: string; members: string[] }
/** What each team is called on the screens: side 0 (team A) is the red elves, side 1 (team B) the green. */
export const TEAM_NAMES = ['Red elves', 'Green elves'] as const;
export interface ProtoView {
  /** `sudden`: level at the bell, the next present taken decides. */
  stage: 'running' | 'sudden' | 'done';
  sudden?: boolean;
  startedAt: number;
  /** The bell (in sudden death: when it is called off). */
  endsAt: number;
  winner: 'A' | 'B' | null;
  rules: PathParams;
  /** The field as of `field.asOf`: side 0 is team A. */
  field: PathField;
  teams: ProtoTeamView[];
  // a phone's own
  myTeam?: 'A' | 'B' | null;
}

/** A view as sent, with the lists and maps a view drops put back. */
export function protoView(raw: unknown): ProtoView {
  const v = raw as ProtoView;
  return {
    ...v, winner: v.winner ?? null, stage: v.stage === 'done' || v.stage === 'sudden' ? v.stage : 'running', field: wholePaths(v.field, v.rules),
    teams: (v.teams || []).map((t) => ({ ...t, members: t.members || [] })),
  };
}
/** The moment a screen draws the field at: now while it runs, as it ended once it is over. */
export const protoClock = (v: Pick<ProtoView, 'stage' | 'field'>, now: number) => (v.stage === 'done' ? v.field.asOf : now);

// ---- where things are drawn ------------------------------------------------------------------------

export interface Pt { x: number; y: number }
/** The picture the field is drawn in: the whole 16:9 shared screen, the village map (the middle 1920 x 1080 of
 *  `/art/village/map.webp`, ten of its pixels to a unit; the map is painted further on every side). */
export const FIELD = { w: 192, h: 108 } as const;
/** Corners cut twice over, `n` times: the smooth line the map's street was painted along. */
function rounded(pts: Pt[], n: number): Pt[] {
  for (let i = 0; i < n; i++) {
    const q: Pt[] = [pts[0]];
    for (let k = 1; k < pts.length; k++) { const a = pts[k - 1], b = pts[k]; q.push({ x: a.x * 0.75 + b.x * 0.25, y: a.y * 0.75 + b.y * 0.25 }, { x: a.x * 0.25 + b.x * 0.75, y: a.y * 0.25 + b.y * 0.75 }); }
    pts = [...q, pts[pts.length - 1]];
  }
  return pts;
}
/** The first map's street, winding through the village from team A's tree (bottom left) to team B's (top right). The
 *  second half is the first turned half a turn about the middle of the map, (96, 60), so it is the same walk from
 *  either end. These corners are the ones the map was painted from: move one and the art no longer fits. */
const CLASH_HALF: Pt[] = [{ x: 15, y: 87 }, { x: 48, y: 87 }, { x: 48, y: 40 }, { x: 80, y: 40 }, { x: 80, y: 60 }, { x: 96, y: 60 }];
const CLASH: Pt[] = rounded([...CLASH_HALF, ...CLASH_HALF.slice(0, -1).reverse().map((q) => ({ x: 192 - q.x, y: 120 - q.y }))], 3);
/** The village's streets. Map 0 is the first one (`CLASH`, laid out by hand, no fork); the others are
 *  in `maps.ts`, each with a fork in either half, painted as `/art/village/map-<id>.webp`. */
type Street = { line: Pt[]; forks: { from: number; to: number; alt: Pt[] }[] };
const pt = ([x, y]: [number, number]): Pt => ({ x, y });
const STREETS: Street[] = [{ line: CLASH, forks: [] },
  ...VILLAGE_MAPS.map((m) => ({ line: m.line.map(pt), forks: m.forks.map((k) => ({ from: k.from, to: k.to, alt: k.alt.map(pt) })) }))];
/** How many village maps there are (a game picks one from its seed). */
export const MAP_COUNT = STREETS.length;
const streetOf = (p: { map?: number }): Street => STREETS[p.map || 0] || STREETS[0];
/** What the rules need to know about a map: which one, and where its street forks. */
export function mapRules(map: number): { map: number; forks?: PathFork[] } {
  const m = VILLAGE_MAPS.find((x) => x.id === map);
  return m ? { map, forks: m.forks.map((k) => ({ from: k.from, to: k.to })) } : { map: 0 };
}

const lengthOf = (pts: Pt[]) => pts.slice(1).reduce((n, q, i) => n + Math.hypot(q.x - pts[i].x, q.y - pts[i].y), 0);
/** The corners of a map's street (its main line), in the picture's units. */
export const streetLine = (p: { map?: number }): Pt[] => streetOf(p).line;

/** The point `along` (0 to 1) a line, and which way the line runs there. */
function walk(pts: Pt[], along: number): Pt & { dx: number; dy: number } {
  let left = Math.max(0, Math.min(1, along)) * lengthOf(pts);
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i], len = Math.hypot(b.x - a.x, b.y - a.y);
    if (left <= len || i === pts.length - 1) { const k = len ? Math.min(1, left / len) : 0; return { x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k, dx: (b.x - a.x) / (len || 1), dy: (b.y - a.y) / (len || 1) }; }
    left -= len;
  }
  return { ...pts[0], dx: 1, dy: 0 };
}
/** Where something `pos` along the line walked at `foe` is (a toy: `alongOf`, then the street's shape), on branch
 *  `lane` where the street forks. */
export function unitPoint(p: Pick<PathParams, 'map'>, foe: number, pos: number, lane = 0): Pt {
  const q = onStreet(p, alongOf(foe, Math.max(0, pos)), lane);
  return { x: q.x, y: q.y };
}
/** The point `along` the village street on a branch (0: its main line), and which way the street runs there. */
function onStreet(p: { map?: number }, along: number, lane: number): Pt & { dx: number; dy: number } {
  const st = streetOf(p);
  const k = lane ? st.forks.find((x) => along > x.from && along < x.to) : undefined;
  return k ? walk(k.alt, (along - k.from) / (k.to - k.from)) : walk(st.line, along);
}
/** The same place, `right` units to the walker's own right (two toys walking at each other step apart this way). */
export function unitPointBeside(p: Pick<PathParams, 'map'>, foe: number, pos: number, right: number, lane = 0): Pt {
  // (a street's own direction is the way `along` grows; a toy walking at side 0 walks against it)
  const q = onStreet(p, alongOf(foe, Math.max(0, pos)), lane), off = foe === 0 ? right : -right;
  return { x: q.x + q.dy * off, y: q.y - q.dx * off };
}
/** How wide the village's street is painted, in the picture's units (`ROAD` in tools/art/village/compose.py). */
export const STREET_WIDTH = 11.6;
/** How far a toy steps to its right to get round one coming the other way, in the picture's units. */
export const LANE = 2.7;
/** How much of a bump is the knock itself; the rest of it the two are already edging round each other. */
const KNOCK = 0.45;
/** How far a toy has stepped aside, 0 to 1. Two toys that have not had their bump walk at each other down the
 *  middle and meet face to face: nothing while the knock lasts, then each edges out round the other. A toy that has
 *  had its bump keeps right whenever one comes the other way (and so does the one coming, bumped or not), widest as
 *  they pass shoulder to shoulder and back to the middle once clear. `same` says whether two toys are on the same
 *  branch of a fork (toys on different branches are nowhere near each other). `posOf` is where a toy is drawn now. */
export function sidestep(u: PathUnit, f: Pick<PathField, 'units'>, p: Pick<PathParams, 'meleeReach' | 'bumpMs'>, posOf: (x: PathUnit) => number, now: number, same: (a: PathUnit, b: PathUnit) => boolean = () => true): number {
  const clear = p.meleeReach * 2, ease = (k: number) => k * k * (3 - 2 * k);
  let most = 0;
  for (const v of f.units) {
    if (v.foe === u.foe) continue;
    const bumping = u.vs === v.id;
    if (!bumping && !(u.done || v.done)) continue;                      // (two that are about to bump: down the middle)
    if (!bumping && !same(u, v)) continue;
    const near = ease(Math.max(0, Math.min(1, 1 - gapOf({ pos: posOf(u) }, { pos: posOf(v) }) / clear)));
    const through = bumping ? Math.max(0, Math.min(1, (1 - ((u.until || 0) - now) / (p.bumpMs || 1) - KNOCK) / (1 - KNOCK))) : 1;
    most = Math.max(most, near * ease(through));
  }
  return most;
}
/** Is a toy in the knock of a bump right now (it shakes; the screen draws a bonk between the two)? */
export const knocked = (u: Pick<PathUnit, 'vs' | 'until'>, p: Pick<PathParams, 'bumpMs'>, now: number) =>
  !!u.vs && (u.until || 0) - now > (p.bumpMs || 0) * (1 - KNOCK);

/** The piece of the line walked at `foe` between two places on it, as points (an elf's reach, drawn on the path). */
export function stretch(p: Pick<PathParams, 'map'>, foe: number, from: number, to: number, steps = 12, lane = 0): Pt[] {
  const a = Math.max(0, Math.min(1, from)), b = Math.max(0, Math.min(1, to));
  return Array.from({ length: steps + 1 }, (_, i) => unitPoint(p, foe, a + ((b - a) * i) / steps, lane));
}

// ---- the footpaths ---------------------------------------------------------------------------------

/** How far from the middle of the street a team's footpath runs: clear of the cobbles (`STREET_WIDTH` across), with
 *  snow between. Where the path is below the street on the picture it runs `BELOW` further out: a defender stands up
 *  from their feet, so there they would otherwise stand in front of the toys. */
export const FOOTPATH = 9.4, BELOW = 3.8;
/** Where a runner of `side` at `pos` is drawn: on its team's own footpath, one side of the street for each team. A
 *  tight corner is rounded off (the average of the places just before and after), so nobody jumps or walks backwards on
 *  the inside of a bend. `out` steps further from the street (teammates standing in one place). */
export function footPoint(p: Pick<PathParams, 'map' | 'forks'>, side: number, pos: number, lane = 0, out = 0): Pt {
  const k = forkAt(p, alongOf(side, pos));
  let x = 0, y = 0, n = 0;
  for (let i = -4; i <= 4; i++) {
    const at = Math.max(0, Math.min(1, pos + i * 0.01));
    const on = k < 0 ? 0 : lane, m = unitPoint(p, side, at, on), b = unitPointBeside(p, side, at, 1, on), far = FOOTPATH + BELOW * Math.max(0, b.y - m.y) + out, w = 5 - Math.abs(i);
    const q = { x: m.x + (b.x - m.x) * far, y: m.y + (b.y - m.y) * far };
    x += q.x * w; y += q.y * w; n += w;
  }
  return { x: x / n, y: y / n };
}
/** Teammates who stand in one place are drawn in a row: how far each is moved along the path and out from it. */
export function huddle(shooters: Shooter[], who: string): number {
  const me = shooters.find((s) => s.id === who)!;
  let by = 0;
  const mates = shooters.filter((s) => s.side === me.side);
  const mine = mates.indexOf(me);
  mates.forEach((s, i) => { const gap = Math.abs(s.pos - me.pos); if (s !== me && gap < HUDDLE && (s.lane ?? 0) === (me.lane ?? 0)) by += (Math.sign(mine - i) * (HUDDLE - gap)) / 2; });
  return by;
}
const HUDDLE = 0.034;
/** Name tags that would lie over each other are stacked: how many rows up each goes. `at` is where each tag's middle
 *  is, `w` how wide each is, `h` how tall they all are. The lowest on the picture keeps its place. */
export function tagRows(at: Pt[], w: number[], h: number): number[] {
  const rows = at.map(() => 0), placed: number[] = [];
  for (const i of at.map((_, k) => k).sort((a, b) => at[b].y - at[a].y || a - b)) {
    for (let tries = 0; tries < at.length && placed.some((j) => Math.abs(at[i].x - at[j].x) < (w[i] + w[j]) / 2 && Math.abs(at[i].y - rows[i] * h - (at[j].y - rows[j] * h)) < h - 1e-6); tries++) rows[i] += 1;
    placed.push(i);
  }
  return rows;
}

// ---- a push on the thumb pad -----------------------------------------------------------------------

/** How far a push looks along the street, and how far back against the push it will follow a bend to get further on. */
const LOOK = 0.4, BACK = 14, STEP = 0.01;
/** Where a push (`dx`, `dy`, as on the shared screen: right and down) sends a runner: along the street whichever way
 *  gets them furthest in that direction, round any bend on the way, and into whichever branch of a fork does. Null
 *  when they are already as far that way as they may go (`front`: a runner stops short of the other team's end). */
export function steerTo(p: Pick<PathParams, 'map' | 'forks' | 'front'>, side: number, me: { pos: number; lane?: number }, dx: number, dy: number): { to: number; lane: number } | null {
  const len = Math.hypot(dx, dy);
  if (!len) return null;
  const least = Math.min(me.pos, p.front ?? 0);
  const from = me.pos, fork = (pos: number) => forkAt(p, alongOf(side, pos)), start = fork(from);
  const at = (pos: number, lane: number) => { const q = unitPoint(p, side, pos, fork(pos) < 0 ? 0 : lane); return (q.x * dx + q.y * dy) / len; };
  const here = at(from, me.lane ?? 0);
  type Way = { gain: number; to: number; lane: number; /** The fork it goes into (-1: none). */ into: number };
  const best: (Way | null)[] = [null, null];
  for (const lane of start < 0 ? [0, 1] : [me.lane ?? 0]) for (const dir of [1, -1]) {
    let top = 0, met = start;
    for (let n = 1; n * STEP <= LOOK; n++) {
      const pos = Math.max(least, Math.min(1, from + dir * n * STEP)), k = fork(pos);
      // (one fork at a time: the branch of the next is chosen when they get there)
      if (k >= 0 && met >= 0 && k !== met) break;
      if (k >= 0) met = k;
      const gain = at(pos, lane) - here;
      if (gain > Math.max(2, (best[lane]?.gain ?? 0) + 1e-6)) best[lane] = { gain, to: pos, lane, into: start < 0 ? met : -1 };
      top = Math.max(top, gain);
      if (gain < top - BACK || pos === least || pos === 1) break;
    }
  }
  let way = (best[1]?.gain ?? 0) > (best[0]?.gain ?? 0) + 1e-6 ? best[1] : best[0];
  // at a fork, both ways on: the branch that lies further the way they push, not the one that happens to end further on
  const [a, b] = best;
  if (a && b && start < 0) {
    const k = way!.into;
    if (k >= 0 && a.into === b.into) {
      const f = p.forks![k], mid = side === 1 ? (f.from + f.to) / 2 : 1 - (f.from + f.to) / 2;
      const more = at(mid, 1) - at(mid, 0);
      if (Math.abs(more) > 3) way = more > 0 ? b : a;
    }
  }
  return way && { to: Math.round(way.to * 1000) / 1000, lane: way.lane };
}
