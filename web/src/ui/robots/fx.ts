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

/** How fast the key in its back turns (radians a second): ticking over at rest, racing as a haymaker is wound. */
export const keySpeed = (wind: number, down = false) => (down ? 0 : 3 + 42 * wind * wind);

/** Reach of a punch relative to its resting position. */
export function reachAt(p: PunchLike, now: number): number {
  const u = punchU(p, now), { hold, back } = DRAW[p.kind];
  if (u >= hold) return -back + (1 + back) * ((u - hold) / (1 - hold)) ** 2;
  const w = u / hold;
  return p.kind === 'heavy' ? -back * w * w * w : -back * Math.sin((w * Math.PI) / 2);
}

export const SHOULDER_PER_REACH = 1.42;

export function smooth(n: number) {
  const v = Math.max(0, Math.min(1, n));
  return v * v * (3 - 2 * v);
}

export function heavyPose(u: number) {
  return { coil: smooth(u / .38), arm: smooth((u - .09) / .46), drive: smooth((u - .64) / .36) };
}

export function followThrough(msSinceImpact: number, missed: boolean) {
  return msSinceImpact < 0 ? 0 : 1 - smooth((msSinceImpact - 24) / (missed ? 380 : 266));
}

/** The newest event number this screen has shown, carried into a frame whose newest is `newest`: a lower number means
 *  the fight has started counting again (a new round of a series), so nothing of it has been shown yet. Without this
 *  the second round had no stars, no sparks and no shake until its events passed the first round's count. */
export const shownMark = (seen: number, newest: number): number => (newest < seen ? 0 : seen);
