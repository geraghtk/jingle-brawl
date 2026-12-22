// Mecha Santa Mayhem as a screen receives it (mecha.ts publicView / projectForPlayer). Everything is
// public: both robots, the course, who has which job. A view drops empty lists and maps, so a screen
// reads it through `mechaView`. No DOM, and nothing from the screens.
import { leanAt, posAt, wholeWalker } from '../engines/walker';
import type { Course, ObstacleKind, WalkParams, Walker } from '../engines/walker';

/** The jobs on a robot, in order (a team's `crew[k]` does job k). */
export const JOBS = ['left', 'right', 'balance', 'arms'] as const;
export type Job = (typeof JOBS)[number];
export const JOB_NAMES: Record<Job, string> = { left: 'Left leg', right: 'Right leg', balance: 'Balance', arms: 'Arms' };
/** Which jobs each thing on the course takes (JOBS order): whose phones are told it is coming. */
export const NEEDS: Record<ObstacleKind, number[]> = { wall: [3], boost: [3], gap: [0, 1], climb: [3, 0, 1, 2], rope: [3, 0, 1, 2], ice: [2] };

export interface MechaTeamView {
  teamId: 'A' | 'B'; captainId: string; members: string[]; crew: string[][];
  /** This robot's own numbers. */
  walk: WalkParams;
  /** The robot as it stood at the moment of this view (a screen works out now from its times). */
  walker: Walker;
  /** What it is coming up to (or is in the middle of), once that is close. */
  ahead?: { id: string; kind: ObstacleKind } | null;
}
export interface MechaView {
  stage: 'running' | 'overtime' | 'done';
  startedAt: number; endsAt: number;
  winner: 'A' | 'B' | null;
  course: Course;
  teams: MechaTeamView[];
  // a phone's own
  myTeam?: 'A' | 'B' | null;
  myJobs?: number[];
}

/** A view as sent, with the lists and maps a view drops put back. */
export function mechaView(raw: unknown): MechaView {
  const v = raw as MechaView;
  return {
    ...v, winner: v.winner ?? null, course: { ...v.course, obstacles: v.course?.obstacles || [] },
    teams: (v.teams || []).map((t) => ({ ...t, members: t.members || [], crew: JOBS.map((_, k) => t.crew?.[k] || []), walker: wholeWalker(t.walker) })),
    myJobs: v.myJobs || [],
  };
}

/** A robot is leaning this far (of 1) before its Balance is asked to push. */
export const LEAN_DUE = 0.45;

/** Which jobs a robot needs NOW (indexes into JOBS): what the shared screen lights in each job's colour, so a crew
 *  watching it knows whose move it is without reading a phone. Nothing while it can do nothing (a stumble, a fall).
 *    walking          the leg that did not step last (either, at the very start)
 *    one leg crouched the other leg, to jump with it
 *    on a climb       the other leg, in turn
 *    on a rope        both legs (a jump lets go) and Balance (a push swings it further)
 *    what is ahead    once it is in reach, the jobs it takes: the arms for a wall, a candle, a chimney or a rope; both
 *                     legs at the edge of a gap. Until then the legs walk up to it.
 *    leaning, or ice  Balance */
export function dueJobs(t: Pick<MechaTeamView, 'walker' | 'ahead' | 'walk'>, now: number, done = false, course?: Pick<Course, 'obstacles'>): number[] {
  const w = t.walker;
  if (done || w.finishedAt || (w.busy && now < w.busyUntil)) return [];
  const due = new Set<number>();
  const other = (leg: number) => (leg === 0 ? 1 : 0);
  const turn = () => { if (w.last === 0 || w.last === 1) due.add(other(w.last)); else { due.add(0); due.add(1); } };
  if (w.grip?.kind === 'rope') { due.add(0); due.add(1); due.add(2); }
  else if (w.grip?.kind === 'climb') turn();
  else if (w.crouch) due.add(other(w.crouch.leg));
  else {
    const kind = t.ahead?.kind;
    // how far off it is (unknown without the course: taken as in reach, as a screen without the course would have it)
    const at = t.ahead && course ? course.obstacles.find((o) => o.id === t.ahead!.id)?.at : undefined;
    const gap = at == null ? 0 : at - posAt(w, now);
    const inReach = gap <= t.walk.reach + 1e-6, atEdge = gap <= t.walk.stride * 0.5 + 1e-6;
    if (kind === 'gap' && atEdge) { due.add(0); due.add(1); }
    else if ((kind === 'wall' || kind === 'climb' || kind === 'rope') && inReach) due.add(3);
    else { turn(); if (kind === 'boost' && inReach) due.add(3); }
    if (kind === 'ice') due.add(2);
  }
  if (Math.abs(leanAt(w, now, t.walk)) > LEAN_DUE) due.add(2);
  return [...due].sort((a, b) => a - b);
}
