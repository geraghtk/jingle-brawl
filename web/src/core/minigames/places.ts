// Who is on which team, and doing what, in a team mini-game: for the instructions before it starts. Teams and jobs are
// dealt before the instructions go up (core/duelgame.ts startTeams, each game's createInitialState), so a phone can be
// told "You are on Team A. Your job: Left leg" before its player says Ready, and the shared screen can show the room.
// A game with no teams has no places.
import { WORKSHOP_ID, WORKSHOP_TEAMS } from './workshop/workshop';
import { JOB_NAMES, JOBS } from './mecha/view';
import type { ArenaView } from './runtime';
import { TEAM_NAMES } from './towerproto/view';
import type { PlayerId } from '../types';

/** A job in a game: its key (what colours and pictures go by), what it is called, and what whoever has it does. */
export interface JobPlace { key: string; name: string; does: string }
export interface TeamPlace { teamId: 'A' | 'B'; name: string; members: { id: PlayerId; jobs: JobPlace[] }[] }

const MECHA_DOES: Record<(typeof JOBS)[number], string> = {
  left: 'STEP in turn with the right leg. At a gap, both legs JUMP together.',
  right: 'STEP in turn with the left leg. At a gap, both legs JUMP together.',
  balance: 'When the robot leans, push it back upright.',
  arms: 'SMASH walls. GRAB candles, chimneys and ropes.',
};

/** A team as every team game's view carries it (a view drops empty lists, so each may be missing). */
interface RawTeam { teamId: 'A' | 'B'; members?: string[]; crew?: (string[] | null | undefined)[] }
const rawTeams = (av: ArenaView): RawTeam[] => Object.values(((av.view || {}) as { teams?: RawTeam[] | Record<string, RawTeam> }).teams || {});
const crewOf = (t: RawTeam, jobs: number, job: (k: number) => JobPlace) =>
  (t.members || []).map((id) => ({ id, jobs: Array.from({ length: jobs }, (_, k) => ((t.crew?.[k] || []).includes(id) ? job(k) : null)).filter((j): j is JobPlace => !!j) }));

/** The teams of the game on now, with each member's jobs; [] when the game has no teams. */
export function teamsIn(av: ArenaView): TeamPlace[] {
  if (av.gameId === 'mecha_santa') {
    return rawTeams(av).map((t) => ({ teamId: t.teamId, name: `Team ${t.teamId}`,
      members: crewOf(t, JOBS.length, (k) => ({ key: JOBS[k], name: JOB_NAMES[JOBS[k]], does: MECHA_DOES[JOBS[k]] })) }));
  }
  if (av.gameId === 'elf_tower_wars' || av.gameId === WORKSHOP_ID) {
    const names = av.gameId === WORKSHOP_ID ? WORKSHOP_TEAMS : TEAM_NAMES;
    return rawTeams(av).map((t, i) => ({ teamId: t.teamId, name: names[i] ?? `Team ${t.teamId}`, members: (t.members || []).map((id) => ({ id, jobs: [] })) }));
  }
  return [];
}

/** One player's place: their team, their teammates and their jobs. Null when they have none (no teams, or not playing). */
export function placeOf(av: ArenaView, pid: PlayerId | undefined): { team: TeamPlace; mates: PlayerId[]; jobs: JobPlace[] } | null {
  if (!pid) return null;
  for (const team of teamsIn(av)) {
    const me = team.members.find((m) => m.id === pid);
    if (me) return { team, mates: team.members.filter((m) => m.id !== pid).map((m) => m.id), jobs: me.jobs };
  }
  return null;
}
