// Elf Tower Wars as a screen receives it (towerproto.ts publicView / projectForPlayer), and where things are
// drawn: the village street and the towers beside it, in one fixed picture (`FIELD`, the map's own units) that
// both the shared screen's stage and the tests read. Everything is public: both teams' presents, every toy and
// elf, every purse. A view drops empty lists and maps, so a screen reads it through `protoView`. No DOM, and
// nothing from the screens.
import { alongOf, gapOf, postBranch, wholePaths } from '../engines/paths';
import type { PathField, PathFork, PathParams, PathUnit } from '../engines/paths';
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
  myPurse?: number;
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
/** Where the village's towers stand, by team and post: the place its elf's face is drawn (the tower's foot is
 *  `TOWER_FOOT` below it). By turns either side of the street, and never two shoulder to shoulder inside a bend;
 *  the map keeps these spots clear. */
const CLASH_POSTS: Pt[][] = [
  [[70.24, 57.6], [85, 35.66], [65.33, 29], [46.62, 35.44], [38.07, 52.37], [37.15, 66.22], [54.87, 83.61], [37.24, 97.07]],
  [[100.89, 67.56], [122.58, 68.98], [126.67, 90.6], [145.38, 84.16], [153.93, 67.23], [133.36, 51.23], [157.03, 44.37], [154.76, 23.2]],
].map((row) => row.map(([x, y]) => ({ x, y })));
/** The village's streets. Map 0 is the first one (`CLASH`, `CLASH_POSTS`, laid out by hand, no fork); the others are
 *  in `maps.ts`, each with a fork in either half, painted as `/art/village/map-<id>.webp`. */
type Street = { line: Pt[]; forks: { from: number; to: number; alt: Pt[] }[]; posts: Pt[][] };
const pt = ([x, y]: [number, number]): Pt => ({ x, y });
const STREETS: Street[] = [{ line: CLASH, forks: [], posts: CLASH_POSTS },
  ...VILLAGE_MAPS.map((m) => ({ line: m.line.map(pt), forks: m.forks.map((k) => ({ from: k.from, to: k.to, alt: k.alt.map(pt) })), posts: m.posts.map((row) => row.map(pt)) }))];
/** How many village maps there are (a game picks one from its seed). */
export const MAP_COUNT = STREETS.length;
const streetOf = (p: { map?: number }): Street => STREETS[p.map || 0] || STREETS[0];
/** What the rules need to know about a map: which one, where its street forks, and the branch each post is beside. */
export function mapRules(map: number): { map: number; forks?: PathFork[]; postLanes?: number[] } {
  const m = VILLAGE_MAPS.find((x) => x.id === map);
  return m ? { map, forks: m.forks.map((k) => ({ from: k.from, to: k.to })), postLanes: m.postLanes } : { map: 0 };
}
/** How far below an elf's face its tower meets the ground, in the village's units. */
export const TOWER_FOOT = 4;
/** How far a post with no spot of its own on the map stands from the street. */
const POST_OFF = 5.5;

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
/** Where `side`'s post `k` stands: its tower's spot on the map (each team's along its own half, by turns either
 *  side of the street); a post the map has no spot for, beside the street where it reaches. */
export function postPoint(p: Pick<PathParams, 'posts' | 'map'>, side: number, k: number): Pt {
  const spot = streetOf(p).posts[side]?.[k];
  return spot ?? unitPointBeside(p, side, p.posts[k] ?? 0, k % 2 ? -POST_OFF : POST_OFF);
}
/** The number a post wears on the shared screen (from 1). Number 1 is a team's front post, the one nearest the
 *  middle, and the numbers climb back toward its own tree. */
export const postNumber = (_p: Pick<PathParams, 'posts'>, _side: number, k: number) => k + 1;
/** Which way along its posts a pad's first (-1) or second (1) hop button goes. The street winds, so left and right
 *  mean nothing on it: the first button is back toward the team's own tree (a higher number), the second forward
 *  toward the middle (a lower one), for both teams. */
export const padDir = (lr: -1 | 1): -1 | 1 => (lr === 1 ? -1 : 1);
/** What a pad's hop button says. */
export const hopLabel = (lr: -1 | 1) => (lr < 0 ? 'Hop back' : 'Hop forward');
/** The post a hop that way would end on (the next free one), or null. */
export function hopTarget(f: Pick<PathField, 'shooters'>, p: Pick<PathParams, 'posts'>, who: string, dir: number): number | null {
  const me = (f.shooters || []).find((s) => s.id === who);
  if (!me) return null;
  const taken = new Set((f.shooters || []).filter((s) => s.side === me.side && s !== me).map((s) => s.post));
  for (let k = me.post + dir; k >= 0 && k < p.posts.length; k += dir) if (!taken.has(k)) return k;
  return null;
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
/** The stretches of street `side`'s post `k` reaches `r` either way: the branch it is beside; from a post where the
 *  street is one, the main line and as much of a fork's other branch as is in reach. */
export function reachLines(p: Pick<PathParams, 'map' | 'posts' | 'forks' | 'postLanes'>, side: number, k: number, r: number, steps = 20): Pt[][] {
  const at = p.posts[k] ?? 0, branch = postBranch(side, k, p);
  if (branch >= 0) return [stretch(p, side, at - r, at + r, steps, branch % 2)];
  const out = [stretch(p, side, at - r, at + r, steps, 0)];
  for (const f of p.forks || []) {
    // (the fork as places on this side's own line, then the part of it in reach)
    const lo = Math.max(at - r, Math.min(alongOf(side, f.from), alongOf(side, f.to))), hi = Math.min(at + r, Math.max(alongOf(side, f.from), alongOf(side, f.to)));
    if (hi - lo > 0.004) out.push(stretch(p, side, lo + 0.001, hi - 0.001, steps, 1));
  }
  return out;
}
