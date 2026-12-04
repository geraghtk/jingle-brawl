// The two Elf Tower Wars prototypes as a screen receives them (towerproto.ts publicView / projectForPlayer),
// and where things are drawn: the shape of the path(s) and the posts beside them, in one fixed picture
// (FIELD_W by FIELD_H) that both the shared screen's stage and the tests read. Everything is public: both
// teams' presents, every toy and elf, every purse. A view drops empty lists and maps, so a screen reads it
// through `protoView`. No DOM, and nothing from the screens.
import { placeOf, wholePaths } from '../engines/paths';
import type { PathField, PathLayout, PathParams } from '../engines/paths';

export interface ProtoTeamView { teamId: 'A' | 'B'; captainId: string; members: string[] }
export interface ProtoView {
  layout: PathLayout;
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

export const FIELD_W = 170, FIELD_H = 72;
export interface Pt { x: number; y: number }
/** The race: team A's path (team B's is its mirror image). It winds down to the tree at its end. */
const RACE: Pt[] = [{ x: 8, y: 5 }, { x: 8, y: 20 }, { x: 76, y: 20 }, { x: 76, y: 42 }, { x: 10, y: 42 }, { x: 10, y: 62 }, { x: 66, y: 62 }];
/** The clash: one path from team A's tree (its start) to team B's, the same seen from either end: a straight line,
 *  so the middle is plainly the middle (a corner also bunched the posts on its inside). */
const CLASH: Pt[] = [{ x: 12, y: 36 }, { x: 158, y: 36 }];
/** How far a post stands from its path. */
export const POST_OFF = 5.5;

const base = (layout: PathLayout) => (layout === 'race' ? RACE : CLASH);
const lengthOf = (pts: Pt[]) => pts.slice(1).reduce((n, q, i) => n + Math.hypot(q.x - pts[i].x, q.y - pts[i].y), 0);
const mirror = (layout: PathLayout, path: number, q: Pt): Pt => (layout === 'race' && path === 1 ? { x: FIELD_W - q.x, y: q.y } : q);
/** How long a path is, in the picture's units (a range of 0.1 reaches a tenth of this either way). */
export const trackLength = (layout: PathLayout) => lengthOf(base(layout));
/** The corners of a path, in the picture's units. */
export const trackLine = (layout: PathLayout, path: number): Pt[] => base(layout).map((q) => mirror(layout, path, q));

/** The point `along` (0 to 1) a base path, and which way the path runs there. */
function walk(pts: Pt[], along: number): Pt & { dx: number; dy: number } {
  let left = Math.max(0, Math.min(1, along)) * lengthOf(pts);
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i], len = Math.hypot(b.x - a.x, b.y - a.y);
    if (left <= len || i === pts.length - 1) { const k = len ? Math.min(1, left / len) : 0; return { x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k, dx: (b.x - a.x) / (len || 1), dy: (b.y - a.y) / (len || 1) }; }
    left -= len;
  }
  return { ...pts[0], dx: 1, dy: 0 };
}
/** Where a point `along` path `path` is, in the picture's units. */
export const trackPoint = (layout: PathLayout, path: number, along: number): Pt => { const q = walk(base(layout), along); return mirror(layout, path, { x: q.x, y: q.y }); };
/** A point beside the path there, `off` units to one side of it. */
export function besidePoint(layout: PathLayout, path: number, along: number, off: number): Pt {
  const q = walk(base(layout), along);
  return mirror(layout, path, { x: q.x + q.dy * off, y: q.y - q.dx * off });
}
/** Where `side`'s post `k` stands. In the clash each team's posts are along its own half, by turns above and below
 *  the path (they are close together along it). */
export function postPoint(p: Pick<PathParams, 'layout' | 'posts'>, side: number, k: number): Pt {
  const at = placeOf(side, p.posts[k] ?? 0, p);
  return besidePoint(p.layout, at.path, at.along, p.layout === 'clash' && k % 2 ? -POST_OFF : POST_OFF);
}
/** The number a post wears on the shared screen (from 1). On the one field team A's run the other way, so that for
 *  both teams a lower number is further left. */
export const postNumber = (p: Pick<PathParams, 'layout' | 'posts'>, side: number, k: number) => (p.layout === 'clash' && side === 0 ? p.posts.length - k : k + 1);
/** Which way along its posts a team's "hop left" (-1) or "hop right" (1) goes: towards the lower or the higher number. */
export const padDir = (p: Pick<PathParams, 'layout'>, side: number, lr: -1 | 1): -1 | 1 => (p.layout === 'clash' && side === 0 ? (lr === 1 ? -1 : 1) : lr);
/** The post a hop that way would end on (the next free one), or null. */
export function hopTarget(f: Pick<PathField, 'shooters'>, p: Pick<PathParams, 'posts'>, who: string, dir: number): number | null {
  const me = (f.shooters || []).find((s) => s.id === who);
  if (!me) return null;
  const taken = new Set((f.shooters || []).filter((s) => s.side === me.side && s !== me).map((s) => s.post));
  for (let k = me.post + dir; k >= 0 && k < p.posts.length; k += dir) if (!taken.has(k)) return k;
  return null;
}
/** Where something `pos` along the line walked at `foe` is (a toy: `placeOf`, then the path's shape). */
export function unitPoint(p: Pick<PathParams, 'layout'>, foe: number, pos: number): Pt {
  const at = placeOf(foe, Math.max(0, pos), p);
  return trackPoint(p.layout, at.path, at.along);
}
/** The piece of the line walked at `foe` between two places on it, as points (an elf's reach, drawn on the path). */
export function stretch(p: Pick<PathParams, 'layout'>, foe: number, from: number, to: number, steps = 12): Pt[] {
  const a = Math.max(0, Math.min(1, from)), b = Math.max(0, Math.min(1, to));
  return Array.from({ length: steps + 1 }, (_, i) => unitPoint(p, foe, a + ((b - a) * i) / steps));
}
