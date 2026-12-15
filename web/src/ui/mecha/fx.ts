// Mecha Santa Mayhem: the sums behind the TV's effects (ui/mecha/scene3d.ts), kept apart from three.js
// so they can be tested. They read the room's view and decide nothing: a footfall is the moment a move
// the screen was watching comes down, a camera punch is a bounce that dies away.
import type { Busy, MoveKind } from '../../core/minigames/engines/walker';
import { SANTA } from './nodes';

// World-space offsets from the obstacle mark. Leave room for the cab at the
// ladder and the parcel rack at landing. Ease back onto the course over two units.
export const STACK = { face: .78, width: .5, cab: 1.34, rack: 1.38 };
export const WALL_CENTER = 1.24;
/** Swing the bent grippers between adjacent holds without raising them across the cab. */
export function climbArm(high: boolean, stepping: boolean, moving: boolean, f: number) {
  const lift = moving ? Math.sin(f * Math.PI) : 0;
  return (high ? 2.02 : 1.48) + (stepping ? .16 : -.16) * lift;
}

export function stackOffset(dx: number, vaultDistance: number): number {
  const approach = STACK.face - STACK.cab;
  const landing = STACK.face + STACK.width + STACK.rack;
  if (dx <= 0) return dx + approach * Math.max(0, 1 + dx / 2);
  if (dx < vaultDistance) return approach + (Math.max(landing, vaultDistance) - approach) * dx / vaultDistance;
  return dx + Math.max(0, landing - vaultDistance) * Math.max(0, 1 - (dx - vaultDistance) / 2);
}

/** Expressive parts of the Blender rig. Positive brow angle raises the inner ends.
 * Keep the face clear of the near mitten and the helmet out of the chimney. */
export function santaPose(move: MoveKind | undefined, busy: Busy | null, lean: number, won: boolean, climbing: boolean) {
  const alarm = !!busy || Math.abs(lean) > .38;
  const delighted = won || move === 'boost';
  const focused = move === 'step' || climbing;
  return {
    yaw: -(climbing ? 12 : won ? 54 : 35) * Math.PI / 180,
    brow: delighted ? .12 : alarm ? .42 : focused ? -.28 : 0,
    lift: delighted || alarm ? .028 : focused ? -.015 : 0,
    smile: delighted ? 1.38 : alarm ? .5 : 1,
    aerial: move === 'boost' ? .65 : move === 'jump' ? .4 : lean * .48,
  };
}

/** Compress at the hips on contact, then settle. Leave a climber's reach alone. */
export function hipSpring(landing: Flight | null, now: number): number {
  if (!landing) return 0;
  const age = now - landing.lands;
  if (age < 0 || age >= 360 || landing.kind === 'pull' || landing.kind === 'rung') return 0;
  const travel = landing.kind === 'step' ? .052 : .155;
  return travel * Math.sin(2 * Math.PI * age / 360) * Math.exp(-age / 150);
}

/** A move the screen has seen in the air. */
export interface Flight { kind: MoveKind; leg: number; at: number; lands: number }

/** How long a camera punch lasts. */
export const PUNCH_MS = 520;
/** How far off its mark (world units, up is positive) the camera is `ageMs` after a thump of size `amp`:
    down first, a couple of smaller bounces, still by PUNCH_MS. */
export function punchAt(amp: number, ageMs: number): number {
  if (!(amp > 0) || ageMs < 0 || ageMs >= PUNCH_MS) return 0;
  const s = ageMs / 1000;
  return -amp * Math.exp(-8 * s) * Math.cos(36 * s) * (1 - ageMs / PUNCH_MS);
}

/** A landing more than this long ago is old news (the screen was away): no dust for it. */
export const LANDING_FRESH_MS = 500;
/** One frame's look at a robot's move. `air`: the move the screen was watching (null: none); `move`: the
    view's move now. Gives the move to watch next, and the one that has just come down (null: none has).
    A move cut short by a topple does not land. */
export function touchdown(air: Flight | null, move: Flight | null | undefined, now: number, busy?: Busy | null): { air: Flight | null; landed: Flight | null } {
  const flying = move && now < move.lands ? { kind: move.kind, leg: move.leg, at: move.at, lands: move.lands } : null;
  if (!air || (flying && flying.at === air.at)) return { air: flying, landed: null };
  const down = now >= air.lands && now - air.lands < LANDING_FRESH_MS && busy !== 'topple';
  return { air: flying, landed: down ? air : null };
}

/** The two robots are this far apart (world units) when the picture splits in two, and this near when it joins again. */
export const SPLIT_AT = 15, JOIN_AT = 12;
/** Should the picture be split: it splits when they are too far apart for one camera to hold both at a
    readable size, and only joins once they are well within range again (so it does not flicker at the edge). */
export function splitFor(gap: number, wasSplit: boolean): boolean {
  return wasSplit ? Math.abs(gap) > JOIN_AT : Math.abs(gap) > SPLIT_AT;
}
/** The strips of a split picture, as fractions of the stage's height from the top: clear of the team panels
    above and the course bar below. Team A's is the upper one. */
export const STRIPS: [{ top: number; height: number }, { top: number; height: number }] = [{ top: 0.265, height: 0.32 }, { top: 0.585, height: 0.32 }];

/** Where a robot hanging on a rope is: the rope hangs from over the middle of the gap and swings through
    `swing` (-1 right back to 1 right forward). In world units, from the pivot. */
// The claw opening sits .24 ahead and 1.30 below its shoulder in the rest pose.
const hands = (SANTA.hip + SANTA.shoulderY + Math.hypot(.24, 1.3)) * SANTA.scale;
const ropeLength = 3.3;
export const ROPE = { length: ropeLength, reach: .72, pivotY: ropeLength + hands - .05, hands, tilt: .22, arm: Math.PI - Math.atan2(.24, 1.3) };
/** `dx`, `y`: where its feet are (so that its raised hands are on the end of the rope: it hangs tilted `lean`, a
    part of the rope's own `angle`, and the hands are `ROPE.hands` up its body from the feet). */
export function hangAt(swing: number): { dx: number; y: number; angle: number; lean: number } {
  const angle = Math.max(-1, Math.min(1, swing)) * ROPE.reach, lean = angle * ROPE.tilt;
  const endX = Math.sin(angle) * ROPE.length, endY = ROPE.pivotY - Math.cos(angle) * ROPE.length;
  return { dx: endX - Math.sin(lean) * ROPE.hands, y: endY - Math.cos(lean) * ROPE.hands, angle, lean };
}

/** Over the top of a climb and down the far side, `f` (0 to 1) of the way through: first across the top, clear of
    it (`over` 0 to 1 of the way along, `y` above the top), then straight down the far side. `top`: how high the
    thing stands. (Kevin, 2026-11-23: it used to sink through the stack on its way across.) */
/** Something solid on the roof, in world units along the track: a wall's bricks, a chimney stack. */
export interface Solid { from: number; to: number; top: number }
/** The robot as the fall sees it: its height from the feet, and how far its body stands out from its middle. */
export const BODY = { tall: 3.1, thick: 0.46, from: 1.0 };
const hitsSolid = (x: number, dir: number, a: number, s: Solid) => {
  for (let d = BODY.from; d <= BODY.tall + 1e-9; d += 0.1) {
    const px = x + dir * d * Math.sin(a), py = d * Math.cos(a);
    if (py <= s.top + BODY.thick && px + BODY.thick > s.from && px - BODY.thick < s.to) return true;
  }
  return false;
};
/** How far (radians, up to `want`) a robot standing at `x` can lean towards `dir` (1 forward, -1 back) before it
    touches a solid. (Its legs are left out: standing at a wall they are already against it.) */
export function leanRoom(x: number, dir: number, want: number, solids: Solid[]): number {
  for (let a = want; a > 1e-6; a -= 0.02) if (!solids.some((s) => hitsSolid(x, dir, a, s))) return a;
  return 0;
}
/** The lean of a robot falling over (`fell` the way the room says it fell, `want` how far): flat on the roof if
    there is room; against a wall in the way it falls back off it instead, and where neither way is clear it goes
    as far as it can, never through the bricks. */
export function fallLean(x: number, fell: number, want: number, solids: Solid[]): number {
  const dir = fell < 0 ? -1 : 1, ahead = leanRoom(x, dir, want, solids);
  if (ahead >= want - 1e-6) return dir * want;
  const back = leanRoom(x, -dir, want, solids);
  return back > ahead ? -dir * back : dir * ahead;
}

export const VAULT_ACROSS = 0.6, VAULT_CLEAR = 0.5;
export function vaultAt(f: number, top: number): { over: number; y: number } {
  const g = Math.max(0, Math.min(1, f));
  if (g < VAULT_ACROSS) { const k = g / VAULT_ACROSS; return { over: k, y: top + VAULT_CLEAR + Math.sin(k * Math.PI) * 0.35 }; }
  const d = (g - VAULT_ACROSS) / (1 - VAULT_ACROSS);
  return { over: 1, y: (top + VAULT_CLEAR) * (1 - d * d) };
}
