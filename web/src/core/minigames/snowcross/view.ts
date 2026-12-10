// What the screens are told about North Pole Snowboard Cross (snowcross.ts). Nothing in a race is secret: every
// rider is on the shared screen. The course is not sent: every screen builds it from the seed (course.ts).
// The game has two forms. The duel (`direct_duel`): one race between the two duelists, stages gate, racing, done.
// The knockout event (`captain_teams`, event.ts): everyone rides, heat by heat; the view then carries `event`
// (the whole bracket and where it has got to) and, on a phone, `my` (where that rider stands).
import type { PlayerId } from '../../types';
import type { PopGrade, Race, SlopeParams } from '../engines/slope';
import { wholeRound } from './bracket';
import type { BracketPlan, HeatLine, RoundName } from './bracket';

export const SNOWCROSS_ID = 'north_pole_snowboard_cross';
/** `board` and `result` are the event's only: the bracket with the call for the next heat, and a heat's result. */
export type Stage = 'board' | 'gate' | 'racing' | 'result' | 'done';
/** A round's name as players read it. */
export const ROUND_LABEL: Record<RoundName, string> = { round1: 'Round one', semi: 'Semi-final', final: 'Final' };
/** What a rider looks like: who they are and what they wear (chosen on the phone before the start). */
/** `hat`, `scarf`, `goggles`: a piece of the shared wardrobe by name, `none`, or `auto` (what that kind of rider wears by habit). */
export interface RiderLook { kind: string; jacket: string; board: string; hat: string; scarf: string; goggles: string }
export const RIDER_KINDS = ['elf', 'polar_bear', 'penguin', 'snowman', 'gingerbread', 'reindeer'] as const;
export const JACKETS = ['team', 'gold', 'sky', 'plum', 'mint', 'navy'] as const;
export const BOARDS = ['stripe', 'flame', 'star', 'plain'] as const;
export const HATS = ['auto', 'pom', 'elf', 'santa', 'tophat', 'earmuffs', 'helmet', 'none'] as const;
export const SCARVES = ['auto', 'striped', 'plain', 'bandana', 'none'] as const;
export const GOGGLES = ['auto', 'classic', 'visor', 'star', 'none'] as const;
export const DEFAULT_LOOK: RiderLook = { kind: 'elf', jacket: 'team', board: 'stripe', hat: 'auto', scarf: 'auto', goggles: 'auto' };
export function wholeLook(raw: unknown): RiderLook {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<RiderLook>;
  return {
    kind: (RIDER_KINDS as readonly string[]).includes(String(r.kind)) ? String(r.kind) : DEFAULT_LOOK.kind,
    jacket: (JACKETS as readonly string[]).includes(String(r.jacket)) ? String(r.jacket) : DEFAULT_LOOK.jacket,
    board: (BOARDS as readonly string[]).includes(String(r.board)) ? String(r.board) : DEFAULT_LOOK.board,
    hat: (HATS as readonly string[]).includes(String(r.hat)) ? String(r.hat) : DEFAULT_LOOK.hat,
    scarf: (SCARVES as readonly string[]).includes(String(r.scarf)) ? String(r.scarf) : DEFAULT_LOOK.scarf,
    goggles: (GOGGLES as readonly string[]).includes(String(r.goggles)) ? String(r.goggles) : DEFAULT_LOOK.goggles,
  };
}

/** One press of Jump as the phone is told it: the race event's number and how it went. */
export interface PopNote { n: number; grade: PopGrade }

/** A heat of the event. `waiting`: seeded or still to be seeded; `on_deck`: called, the bracket is up (stage
 *  `board`); `riding`: in the gate or on the hill; `done`: its result is in `lines`. */
export type HeatState = 'waiting' | 'on_deck' | 'riding' | 'done';
export interface EventHeatView {
  /** Who rides it, in lane order as seeded. Empty until the round before it has been ridden. */
  riders: PlayerId[];
  /** Its result, best first (bracket.ts `HeatLine`: place from 1, `ms` the race time of a rider who finished, `m`
   *  metres ridden, `dns` did not start). Only when `state` is `done`. */
  lines?: HeatLine[];
  /** Only one rider was there to start: they went through without a race. */
  walkover?: boolean;
  /** While it is `riding`: riders who were not there at the gate (they are not in the view's `order`). */
  dns?: PlayerId[];
  state: HeatState;
}
/** Every heat of a round, in riding order: as many as the plan says, seeded or not. */
export interface EventRoundView { name: RoundName; heats: EventHeatView[] }
export interface EventTeamView { teamId: 'A' | 'B'; captainId: PlayerId; memberIds: PlayerId[] }

/** The knockout event, the same for every screen. Everything a bracket board, an "Up next" banner and a result
 *  card need: no screen works a rule out for itself. */
export interface SnowcrossEventView {
  /** The two teams as dealt (a bot filling in on the short team is a member like anyone). */
  teams: EventTeamView[];
  /** Each entrant's team. */
  teamOf: Record<PlayerId, 'A' | 'B'>;
  /** The rounds, heat sizes, how many of each heat go through and the fastest-loser places for this field, and how
   *  many races that is. */
  plan: BracketPlan;
  rounds: EventRoundView[];
  /** The heat that is on deck (stage `board`), on the hill (`gate`, `racing`) or just ridden (`result`), as
   *  indexes into `rounds` and its `heats`. Null once the event is over. */
  at: { round: number; heat: number } | null;
  /** That heat for a heading: its round, its number in the round from 1, and how many heats the round has. */
  roundName: RoundName | null; heatNo: number; heatsInRound: number;
  /** The heat after that one ("you ride after this race"); empty when the next one is not seeded yet or there is none. */
  next: PlayerId[];
  /** Everyone who has gone through as a fastest loser, in the order it happened. */
  lucky: PlayerId[];
  /** While a round with fastest-loser places is being ridden (the plan's, or places a heat with too few starters
   *  left over): who holds them as the round stands. Never a rider who did not start. */
  bestOfRest: PlayerId[];
  /** Everyone still in the event who has gone through a round (those in a heat's places to go through as its
   *  result comes in, fastest losers once the round is in). */
  through: PlayerId[];
  /** Everyone knocked out so far, and the round each went out in. A loser is out the moment the places left cannot
   *  be theirs as the round stands (only a later heat with too few starters could still hand one back). */
  out: PlayerId[];
  outIn: Record<PlayerId, RoundName>;
  /** Every entrant's look, chosen or not. */
  allLooks: Record<PlayerId, RiderLook>;
  /** Once the final is in: gold, silver, bronze (fewer in a field of two), and the team that takes the duel
   *  (absent when the final was dead level between the teams: the host decides). */
  podium?: PlayerId[];
  winnerTeam?: 'A' | 'B';
}

/** Where one rider stands in the event, most pressing first: `out` knocked out; `riding` in the gate or on the
 *  hill; `on_deck` called for the heat about to start; `next` in the heat after the current one; `lucky` through
 *  as a fastest loser and not yet called; `through` through by their place in a heat (its winner, or its runner-up
 *  where the top two go on) and not yet called (and the final's winner once it is over); `waiting` anything else (their heat is further off, or they lost a heat and hold a
 *  fastest-loser place while the round is still being ridden: see `bestOfRest`). */
export type MyStatus = 'riding' | 'on_deck' | 'next' | 'waiting' | 'through' | 'lucky' | 'out';
export interface MyEventView {
  status: MyStatus;
  team: 'A' | 'B';
  /** The round they went out in (status `out`). */
  outIn?: RoundName;
  /** Their heat to come, when it is seeded: where it is in `rounds`, and how many races start before it (0: it is
   *  the one on deck or on the hill; 1: the one after). */
  heat?: { round: number; heat: number };
  racesAway?: number;
  /** Their last heat ridden: its round, their place, their time if they finished, whether they did not start. */
  last?: { round: RoundName; place: number; ms?: number; dns?: boolean };
}

export interface SnowcrossView {
  stage: Stage;
  /** `board`: when the heat on deck is called to the gate. `gate`: when it drops. `racing`: the long stop.
   *  `result`: when the next heat is called. */
  stageEndsAt: number;
  /** The course of the race on the hill (the event: one course a round). */
  seed: number;
  /** The riders of the race on the hill, by lane: the two duelists, or the event's heat (two to four; on the
   *  `board` the heat on deck as seeded, from the gate on only those who started). A lane keeps its index in
   *  `looks`, `pops` and `race.r`. */
  order: PlayerId[];
  looks: RiderLook[];
  length: number;
  race: Race;
  slope: SlopeParams;
  /** Once the first is over the line: when the race is called for the rest. */
  graceEndsAt?: number;
  /** The last press of Jump by each rider in this race (the phone says how it went). */
  pops: (PopNote | null)[];
  /** Who won the duel's race, or the event's final. */
  winner?: PlayerId;
  /** The knockout event (absent in the duel). */
  event?: SnowcrossEventView;
  /** A phone: who holds it, their lane in `order` (null when they are not in this race), and in the event where they stand. */
  me?: PlayerId;
  mySeat?: number | null;
  my?: MyEventView;
}

const list = <T>(raw: unknown): T[] => (Array.isArray(raw) ? raw : raw && typeof raw === 'object' ? Object.values(raw as Record<string, T>) : []);

function eventView(raw: Partial<SnowcrossEventView>): SnowcrossEventView {
  const plan = (raw.plan || {}) as Partial<BracketPlan>;
  const looks = (raw.allLooks || {}) as Record<PlayerId, unknown>;
  return {
    ...(raw as SnowcrossEventView),
    teams: list<EventTeamView>(raw.teams).map((t) => ({ ...t, memberIds: list<PlayerId>(t.memberIds) })),
    teamOf: raw.teamOf || {},
    plan: { races: plan.races || 0, rounds: list<BracketPlan['rounds'][number]>(plan.rounds).map(wholeRound) },
    rounds: list<EventRoundView>(raw.rounds).map((r) => ({ name: r.name, heats: list<EventHeatView>(r.heats).map((h): EventHeatView => ({
      ...h, riders: list<PlayerId>(h.riders), state: h.state || 'waiting',
      ...(h.lines ? { lines: list<HeatLine>(h.lines).map((l) => ({ ...l, m: l.m || 0 })) } : {}), ...(h.dns ? { dns: list<PlayerId>(h.dns) } : {}),
    })) })),
    at: raw.at ? { round: raw.at.round || 0, heat: raw.at.heat || 0 } : null,
    roundName: raw.roundName ?? null, heatNo: raw.heatNo || 0, heatsInRound: raw.heatsInRound || 0,
    next: list<PlayerId>(raw.next), lucky: list<PlayerId>(raw.lucky), bestOfRest: list<PlayerId>(raw.bestOfRest),
    through: list<PlayerId>(raw.through), out: list<PlayerId>(raw.out), outIn: raw.outIn || {},
    allLooks: Object.fromEntries(Object.keys(raw.teamOf || looks).map((id) => [id, wholeLook(looks[id])])),
    ...(raw.podium ? { podium: list<PlayerId>(raw.podium) } : {}),
  };
}

/** A view as it arrives: empty lists and nulls do not travel. There are always at least two lanes. */
export function snowcrossView(raw: unknown): SnowcrossView {
  const v = (raw || {}) as Partial<SnowcrossView>;
  const race = (v.race || { asOf: 0, r: [], events: [], n: 0 }) as Race;
  const rider = (r: unknown) => ({ s: 0, x: 0, th: 0, v: 0, steer: 0, ...((r as object) || {}) });
  const order = list<PlayerId>(v.order), riders = list<unknown>(race.r);
  const looks = (v.looks || []) as unknown[];
  const pops = (v.pops || []) as SnowcrossView['pops'];
  const lanes = Array.from({ length: Math.max(2, order.length, riders.length) }, (_, i) => i);
  return {
    ...(v as SnowcrossView),
    stage: v.stage || 'gate', stageEndsAt: v.stageEndsAt || 0, seed: v.seed || 0, length: v.length || 0,
    order: lanes.map((i) => order[i] ?? ''),
    looks: lanes.map((i) => wholeLook(looks[i])),
    race: { asOf: race.asOf || 0, n: race.n || 0, events: race.events || [], r: lanes.map((i) => rider(riders[i])) },
    pops: lanes.map((i) => pops[i] ?? null),
    ...(v.event ? { event: eventView(v.event) } : {}),
  };
}
