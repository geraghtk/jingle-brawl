// The Great Gift Conveyor as a screen receives it (conveyor.ts publicView / projectForPlayer): both
// belts for everyone, and a phone's own team and stations. A toy's position is as of the belt's
// `asOf`; a screen draws it where it is now (engines/belt posAt) with no message per frame. A view
// drops empty lists and maps: normalise with conveyorView(). No DOM, and nothing from the screens.
import type { Zone } from '../engines/belt';
import type { PartKind, ToyKind } from './conveyor';

/** A toy on a belt. Kinds are indexes into the view's `kinds`: the toy's own, what each station should get (a boss
 *  wants another kind at one), the three pieces each station offers, and what has been fitted (-1: nothing yet). */
export interface ConveyorToyView { id: string; pos: number; kind: number; boss: boolean; want: number[]; choices: number[][]; fitted: number[]; stowaway: boolean }
/** A creature: what it was meant to be, what went on it and who fitted each piece, how many are wrong, its name. */
export interface ConveyorCreatureView { id: string; teamId: 'A' | 'B'; kind: number; boss: boolean; want: number[]; fitted: number[]; by: string[]; wrong: number; name: string }
export interface ConveyorTeamView {
  teamId: 'A' | 'B'; captainId: string; members: string[];
  /** Who works each station, by `parts`. */
  crew: string[][];
  delivered: number; rejected: number; stolen: number;
  /** Creatures made in all, and the newest few. */
  made: number; creatures: ConveyorCreatureView[];
  /** How fast the belt runs: its level (shown), and belt lengths a second as of `asOf`. */
  level: number; speed: number; asOf: number;
  toys: ConveyorToyView[];
}
/** The creature parade: the line-up, in the order they take the floor; each has `stepMs`, and the last one's ends at `endsAt`. */
export interface ConveyorParadeView { endsAt: number; stepMs: number; candidates: ConveyorCreatureView[] }
/** Which of the parade's creatures has the floor at `now` (the last one keeps it once the parade is over). */
export function paradeTurn(p: ConveyorParadeView, now: number): number {
  const n = p.candidates.length, step = p.stepMs || 1;
  return Math.max(0, Math.min(n - 1, Math.floor((now - (p.endsAt - n * step)) / step)));
}
export interface ConveyorView {
  /** `parade`: the winner is settled (`winner`) and the creatures are shown off one at a time. */
  stage: 'running' | 'overtime' | 'parade' | 'done'; endsAt: number; quota: number; winner: 'A' | 'B' | null;
  kinds: readonly ToyKind[]; parts: readonly PartKind[]; variants: number; zones: Zone[];
  teams: ConveyorTeamView[];
  parade?: ConveyorParadeView;
  myTeam?: 'A' | 'B' | null;
  /** The stations this phone works (indexes into `parts`). */
  myStations?: number[];
}

const creature = (c: ConveyorCreatureView): ConveyorCreatureView => ({ ...c, kind: c.kind ?? 0, boss: !!c.boss, want: c.want || [], fitted: c.fitted || [], by: c.by || [], wrong: c.wrong || 0, name: c.name || '' });

/** A view as it arrives: empty lists don't always travel. */
export function conveyorView(raw: unknown): ConveyorView {
  const v = (raw || {}) as ConveyorView;
  const parts = v.parts || [];
  return {
    ...v, kinds: v.kinds || [], parts, zones: v.zones || [], myStations: v.myStations || [],
    teams: (v.teams || []).map((t) => ({
      ...t, members: t.members || [], crew: parts.map((_, k) => t.crew?.[k] || []), made: t.made || 0, creatures: (t.creatures || []).map(creature),
      toys: (t.toys || []).map((y) => ({ ...y, kind: y.kind ?? 0, boss: !!y.boss, want: y.want || [], choices: parts.map((_, k) => y.choices?.[k] || []), fitted: y.fitted || [], stowaway: !!y.stowaway })),
    })),
    ...(v.parade ? { parade: { ...v.parade, candidates: (v.parade.candidates || []).map(creature), stepMs: v.parade.stepMs || 3000 } } : {}),
  };
}
