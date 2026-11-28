// Nutcracker Knockout's scene sums that are easy to get wrong, kept pure so they can be tested (the scene itself
// needs WebGL). A haymaker is drawn back for most of its time and thrown in the rest: the drawing back is the
// tell the other player dodges on (no phone says it is coming), so it is made a show of.

/** The share of a punch's time spent drawing back before it is thrown, and how far back it goes. */
export const DRAW = { jab: { hold: 0.5, back: 0.45 }, heavy: { hold: 0.72, back: 1.05 } } as const;

export interface PunchLike { kind: 'jab' | 'heavy'; at: number; lands: number }

/** How far through its time a punch is at `now`, 0 to 1. */
export const punchU = (p: PunchLike, now: number) => Math.max(0, Math.min(1, (now - p.at) / Math.max(1, p.lands - p.at)));

/** A haymaker's wind-up at `now`: `wind` runs 0 to 1 while it is drawn back (and stays 1 once thrown, until it lands);
 *  `thrown`: the arm is on its way. Anything else (no punch, a jab): no wind-up at all. */
export function windUp(p: PunchLike | undefined | null, now: number): { wind: number; thrown: boolean } {
  if (!p || p.kind !== 'heavy') return { wind: 0, thrown: false };
  const u = punchU(p, now), hold = DRAW.heavy.hold;
  return u < hold ? { wind: u / hold, thrown: false } : { wind: 1, thrown: true };
}

/** The windmill: how far round (radians) the winding arm has swung. One whole turn by the time it is thrown, slow at
 *  first and whipping round at the end, so the arm is back where the throw starts from with no jump. The glove rears up
 *  and back over the shoulder first, away from the other robot, drops behind and comes through from below (it first
 *  went the other way, down and towards the target: Kevin, 2026-11-24, "should it be the opposite direction?"). */
export const windmill = (wind: number) => Math.PI * 2 * wind * wind;

/** How fast the key in its back turns (radians a second): ticking over at rest, racing as a haymaker is wound. */
export const keySpeed = (wind: number, down = false) => (down ? 0 : 3 + 42 * wind * wind);

/** How far a punching arm is thrown at `now`: 0 at rest, negative drawn back, 1 at full reach. A jab is drawn back
 *  at once and snapped out. A haymaker's arm is going round (`windmill`) for its wind-up, so its drawing back comes
 *  late and gently (a cube): the two movements used to pull against each other at the start and the arm dipped before
 *  it lifted. Thrown, both go out on a square (slow off the mark, fastest at the chin). */
export function reachAt(p: PunchLike, now: number): number {
  const u = punchU(p, now), { hold, back } = DRAW[p.kind];
  if (u >= hold) return -back + (1 + back) * ((u - hold) / (1 - hold)) ** 2;
  const w = u / hold;
  return p.kind === 'heavy' ? -back * w * w * w : -back * Math.sin((w * Math.PI) / 2);
}

/** How much the winding arm's elbow straightens as it goes round, 0 to 1: nothing at either end of the wind-up (so the
 *  arm is bent as it was when the turn starts and bent again as it is thrown: it used to snap in one frame), most in
 *  the middle, when the glove is furthest out. */
export const armOut = (wind: number) => Math.sin(Math.PI * Math.max(0, Math.min(1, wind))) ** 2;

/** How far a shoulder turns for a unit of reach (the scene's own figure, here so the whole wind-up can be tested). */
export const SHOULDER_PER_REACH = 1.42;
/** The winding shoulder's turn from its fighting stance at `now`, wind-up and throw together. */
export function haymakerShoulder(p: PunchLike, now: number): number {
  const { wind, thrown } = windUp(p, now);
  return reachAt(p, now) * SHOULDER_PER_REACH + (thrown ? Math.PI * 2 : windmill(wind));
}

