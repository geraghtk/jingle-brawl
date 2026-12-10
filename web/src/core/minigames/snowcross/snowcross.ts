// North Pole Snowboard Cross. Two riders race one course down the hill on the shared screen, each steered from a
// phone: tilt it (or slide a thumb) to turn, press Jump at the lip of a jump. The room is the referee
// (engines/slope.ts): steering is a level from -3 to 3, where 1 and 2 carve and 3 is oversteer, the sharpest turn,
// which skids and loses speed; a jump pops higher and further the nearer its lip the button was pressed. Riders
// side by side push apart with no speed lost; close behind the other there is a slipstream. The course is built
// from the game's seed (course.ts) and is never stored.
//   direct_duel    the two duelists race; everyone else watches the shared screen.
//                  First over the line wins. The other has `graceMs` to finish. A race nobody finishes is called
//                  at the long stop for whoever is further down the hill; dead level goes to the host.
//   captain_teams  a knockout for the whole table, in two teams under the duelists (event.ts): heats of two to
//                  four, semi-finals and a final in this one game. `state.event` is there, and `order`, `seed`
//                  and `race` are the heat on deck or on the hill.
import type { PlayerId } from '../../types';
import type { GameDefinition, GameResult, MatchCtx, Transition } from '../contracts';
import { advance, canPop, clampLevel, DEFAULT_SLOPE, jumpFor, leader, msToLip, newRace, pop, shiftRace, steer, wholeRace } from '../engines/slope';
import type { Race, SlopeParams } from '../engines/slope';
import type { TeamAssignment } from '../engines/teams';
import { headToHead } from '../scoring';
import { MAX_ENTRANTS, MIN_ENTRANTS } from './bracket';
import { courseOf, hillAt } from './course';
import type { Course } from './course';
import { createEvent, entrantsOf, eventDeadline, eventTick, eventView, metres, myEvent, shiftEvent, wholeEvent } from './event';
import type { EventState } from './event';
import { DEFAULT_LOOK, SNOWCROSS_ID, wholeLook } from './view';
import type { RiderLook, SnowcrossView, Stage } from './view';

export interface SnowcrossConfig {
  gateMs: number;            // in the gate before it drops
  graceMs: number;           // what the rest get once the first rider is home
  longStopMs: number;        // a race nobody finishes is called here
  tickMs: number;            // how often the room looks at the race when nobody is pressing
  /** A course by its seed (absent: from the game's dice). */
  course?: number;
  slope: SlopeParams;
  // the knockout event (captain_teams)
  firstCallMs: number;       // the bracket and the first heat's call, before anyone rides
  callMs: number;            // the bracket and the call before every later heat
  resultMs: number;          // a heat's result on the screens
  walkoverMs: number;        // the same for a heat only one rider was there for
  rewardBase: number;        // Party points to each member of the winning team
  /** Party points for gold, silver and bronze (event.ts `eventRewards` is the one reader). */
  medalRewards: [number, number, number];
  /** The teams, when the experience dealt them (the lab, a duel); else dealt here. */
  teams?: TeamAssignment;
}
export const DEFAULTS: SnowcrossConfig = {
  gateMs: 3500, graceMs: 8000, longStopMs: 150_000, tickMs: 400, slope: DEFAULT_SLOPE,
  firstCallMs: 9000, callMs: 7000, resultMs: 5000, walkoverMs: 2500, rewardBase: 1, medalRewards: [3, 2, 1],
};

export interface SnowcrossState {
  cfg: SnowcrossConfig;
  /** The riders of the race on the hill, in lane order: the two duelists, or the event's heat. */
  order: PlayerId[];
  seed: number;
  stage: Stage;
  stageEndsAt: number;
  race: Race;
  looks: Record<PlayerId, RiderLook>;
  graceEndsAt?: number;
  /** The last press of Jump by each rider: the event's number and how it went. */
  pops: Record<PlayerId, { n: number; grade: NonNullable<Race['events'][number]['grade']> }>;
  winner?: PlayerId;
  /** The knockout event (captain_teams). */
  event?: EventState;
}

export type SnowcrossAction = { kind: 'steer'; level: number } | { kind: 'jump' } | { kind: 'look'; look: RiderLook };

const lanes = (raw: unknown): PlayerId[] => (Array.isArray(raw) ? raw : Object.values((raw || {}) as Record<string, PlayerId>));
const whole = (s: SnowcrossState): SnowcrossState => ({
  ...s, order: lanes(s.order), seed: s.seed || 0, race: wholeRace(s.race), looks: s.looks || {}, pops: s.pops || {},
  ...(s.event ? { event: wholeEvent(s.event) } : {}),
});
/** A rider's lane in the race on the hill, or null. */
const seat = (s: SnowcrossState, pid: PlayerId): number | null => { const i = s.order.indexOf(pid); return i >= 0 ? i : null; };
const courseFor = (s: SnowcrossState): Course => courseOf(s.seed);

function finish(ctx: MatchCtx, s: SnowcrossState, reason: string): Transition<SnowcrossState> {
  const duelists = ctx.duelists || ([s.order[0], s.order[1]] as [PlayerId, PlayerId]);
  const ahead = leader(s.race);
  const scores = { [s.order[0]]: ahead === 0 ? 1 : 0, [s.order[1]]: ahead === 1 ? 1 : 0 };
  const result: GameResult = headToHead.result(snowcross.id, ctx.instanceId, ctx.mode, { scores, reason }, duelists);
  const [a, b] = s.race.r;
  const state: SnowcrossState = { ...s, stage: 'done', ...(ahead != null ? { winner: s.order[ahead] } : {}) };
  const metrics = { course: s.seed, slope: s.cfg.slope.version, times: [a.done ? a.done - (s.stageEndsAt - s.cfg.longStopMs) : null, b.done ? b.done - (s.stageEndsAt - s.cfg.longStopMs) : null] };
  return { state, result: { ...result, metrics: { ...result.metrics, ...metrics } }, events: [`🏂 North Pole Snowboard Cross: ${reason}`] };
}

/** Bring the race up to `now`, and call it if it is over. */
function tick(ctx: MatchCtx, s: SnowcrossState): Transition<SnowcrossState> {
  const course = courseFor(s);
  const race = advance(s.race, Math.min(ctx.now, s.stageEndsAt), course, s.cfg.slope);
  let next: SnowcrossState = { ...s, race };
  const [a, b] = race.r;
  if (a.done && b.done) {
    const gap = Math.abs(a.done - b.done) / 1000;
    return finish(ctx, next, a.done === b.done ? 'a dead heat' : `won by ${gap < 0.1 ? 'a nose' : `${gap.toFixed(1)} seconds`}`);
  }
  if (a.done || b.done) {
    if (next.graceEndsAt == null) next = { ...next, graceEndsAt: (a.done || b.done)! + s.cfg.graceMs };
    if (ctx.now >= next.graceEndsAt!) return finish(ctx, next, `won by ${metres(course.length - Math.min(a.s, b.s))}`);
  }
  if (ctx.now >= s.stageEndsAt) {
    const gap = Math.abs(a.s - b.s);
    return finish(ctx, next, a.done || b.done ? `won by ${metres(course.length - Math.min(a.s, b.s))}` : gap < 1e-6 ? 'nobody got down the hill' : `time was called: ${metres(gap)} ahead`);
  }
  return { state: next, deadlines: [{ id: 'tick', at: Math.min(ctx.now + s.cfg.tickMs, next.graceEndsAt ?? Infinity, s.stageEndsAt) }] };
}

/** What a simulated hand would lean now: toward the inside of the turn ahead and against its push, by how well it plays. */
export function handSteer(race: Race, i: number, c: Course, p: SlopeParams, skill: number, dice: () => number): number {
  const r = race.r[i];
  const look = Math.max(10, r.v * (0.5 + 0.6 * (1 - skill)));
  const here = hillAt(c, Math.min(r.s, c.length - 1)), ahead = hillAt(c, Math.min(r.s + look, c.length - 1));
  const lineX = Math.sign(ahead.curve) * c.half * 0.45 * Math.min(1, Math.abs(ahead.curve) * 40) + (dice() - 0.5) * (1 - skill) * 6;
  const push = here.curve * r.v * r.v * p.drift * (1 - here.bank * p.bankHelp);          // m/s the turn carries them out
  const across = Math.max(-1, Math.min(1, ((lineX - r.x) * 0.8 + push) / Math.max(4, r.v)));
  const want = Math.asin(across), size = Math.abs(want);
  // (oversteer only when the line is badly lost: a beginner reaches for it sooner)
  const level = size < p.lean[0] * 0.5 ? 0 : size < (p.lean[0] + p.lean[1]) / 2 ? 1 : size < p.lean[1] + (p.lean[2] - p.lean[1]) * (0.3 + 0.6 * skill) ? 2 : 3;
  return Math.sign(want) * level;
}

export const snowcross: GameDefinition<SnowcrossConfig, SnowcrossState, SnowcrossAction> = {
  id: SNOWCROSS_ID, version: '1', label: 'North Pole Snowboard Cross', emoji: '🏂',
  rules: 'Race down the hill on the shared screen. Tilt your phone to steer (or slide your thumb): lean a little to carve, and lean too far and the board skids and slows. Press Jump right at the lip of a jump to fly higher and further. As a duel, the two duellists race and the first over the line wins. As a team knockout, everyone rides for one of the duellists: heat by heat the fastest go through, and the team of the rider who wins the final takes the duel. Gold, silver and bronze earn Party points.',
  categories: ['real_time_action', 'physical_coordination', 'cross_device', 'team_based'],
  supportedModes: ['captain_teams', 'direct_duel'],
  maxPlayers: MAX_ENTRANTS,
  // a prototype until the owner has played it: only the Game Lab of a server with the preview switch starts it
  preview: true,
  compatibility: {
    version: 1, environments: ['in_person', 'remote', 'hybrid'], displayRole: 'required_shared_world', topology: ['phone_to_shared_display'],
    devices: [{ feature: 'motion', required: false, fallback: 'a slider under the thumb, or the arrow keys' }, { feature: 'touch', required: false, fallback: 'the arrow keys and the space bar' }, { feature: 'haptics', required: false }],
    players: { min: MIN_ENTRANTS, max: MAX_ENTRANTS }, modes: ['captain_teams', 'direct_duel'],
  },

  validateConfig(raw) {
    const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<SnowcrossConfig>;
    const c: SnowcrossConfig = { ...DEFAULTS, ...r, slope: { ...DEFAULT_SLOPE, ...(r.slope || {}) } };
    if (!(c.gateMs >= 0 && c.graceMs >= 0 && c.longStopMs > 0 && c.tickMs >= 50 && c.slope.stepMs >= 10 && c.slope.popWindowMs > c.slope.perfectMs)) throw new Error('bad North Pole Snowboard Cross settings');
    if (c.course != null && !(Number.isFinite(c.course) && c.course >= 0)) throw new Error('bad North Pole Snowboard Cross settings');
    const ms = [c.firstCallMs, c.callMs, c.resultMs, c.walkoverMs], medals = c.medalRewards;
    if (!ms.every((n) => Number.isFinite(n) && n >= 0) || !(Number.isFinite(c.rewardBase) && c.rewardBase >= 0)) throw new Error('bad North Pole Snowboard Cross settings');
    if (!Array.isArray(medals) || medals.length !== 3 || !medals.every((n) => Number.isFinite(n) && n >= 0)) throw new Error('bad North Pole Snowboard Cross settings');
    return c;
  },

  // somebody is nearly always further down the hill; two riders exactly level at the long stop go to the host
  // (in the knockout: the final's two, when they ride for different teams)
  canAlwaysResolve: (mode, _c, players) => (mode === 'direct_duel' ? { ok: true }
    : mode !== 'captain_teams' ? { ok: false, reason: 'a duel or a team knockout only' }
    : players >= MIN_ENTRANTS && players <= MAX_ENTRANTS ? { ok: true } : { ok: false, reason: `the knockout holds ${MIN_ENTRANTS} to ${MAX_ENTRANTS} riders` }),

  createInitialState(ctx, c) {
    if (ctx.mode === 'captain_teams') return createEvent(ctx, c);
    const order: PlayerId[] = ctx.duelists || [ctx.participants[0], ctx.participants[1]];
    const seed = c.course ?? Math.floor(ctx.rng() * 0x7fffffff);
    const stageEndsAt = ctx.now + c.gateMs;
    const state: SnowcrossState = { cfg: c, order, seed, stage: 'gate', stageEndsAt, race: newRace(stageEndsAt, c.slope), looks: {}, pops: {} };
    return { state, deadlines: [{ id: 'stage', at: stageEndsAt }] };
  },

  validateAction(ctx, raw, who, action) {
    const s = whole(raw);
    const i = seat(s, who);
    const a = action as { kind?: unknown; level?: unknown; look?: unknown } | null;
    if (s.event) {
      if (!entrantsOf(s.event).includes(who)) return { ok: false, error: 'You are not in this event' };
      if (s.stage === 'done') return { ok: false, error: 'The event is over' };
      // a look can be changed between rides, by anyone still to ride or not: only a rider on the hill has to keep theirs
      if (a?.kind === 'look') return i != null && s.stage === 'racing' ? { ok: false, error: 'The race has started' } : { ok: true, action: { kind: 'look', look: wholeLook(a.look) } };
      if (i == null) return { ok: false, error: 'You are not in this race' };
      if (s.stage === 'result') return { ok: false, error: 'The race is over' };
    } else {
      if (i == null) return { ok: false, error: 'Only the two duellists race' };
      if (s.stage === 'done') return { ok: false, error: 'The race is over' };
      if (a?.kind === 'look') {
        if (s.stage !== 'gate') return { ok: false, error: 'The race has started' };
        return { ok: true, action: { kind: 'look', look: wholeLook(a.look) } };
      }
    }
    if (a?.kind === 'steer') {
      if (typeof a.level !== 'number' || !Number.isFinite(a.level)) return { ok: false, error: 'Steer which way?' };
      // (in the gate, and on deck before it, a lean is kept for the drop: the phone is already tilted)
      return { ok: true, action: { kind: 'steer', level: clampLevel(a.level) } };
    }
    if (a?.kind === 'jump') {
      if (s.stage !== 'racing') return { ok: false, error: 'Wait for the gate' };
      const race = advance(s.race, Math.min(ctx.now, s.stageEndsAt), courseFor(s), s.cfg.slope);
      if (!canPop(race, i, ctx.now)) return { ok: false, error: 'Not yet' };
      return { ok: true, action: { kind: 'jump' } };
    }
    return { ok: false, error: 'Steer or jump' };
  },

  reduce(ctx, raw, who, a) {
    const s = whole(raw);
    if (a.kind === 'look') return { state: { ...s, looks: { ...s.looks, [who]: a.look } } };
    const i = seat(s, who)!;
    if (s.stage === 'gate' || s.stage === 'board') return { state: { ...s, race: steer(s.race, i, a.kind === 'steer' ? a.level : 0) } };
    const t = s.event ? eventTick(ctx, s) : tick(ctx, s);
    if (t.result || t.state.stage !== 'racing') return t;
    if (a.kind === 'steer') return { ...t, state: { ...t.state, race: steer(t.state.race, i, a.level) } };
    const race = pop(t.state.race, i, ctx.now, courseFor(s), s.cfg.slope);
    const e = race.events[race.events.length - 1];
    return { ...t, state: { ...t.state, race, pops: { ...t.state.pops, [who]: { n: e.n, grade: e.grade || 'miss' } } } };
  },

  onDeadline(ctx, raw, id) {
    const s = whole(raw);
    if (s.event) return eventDeadline(ctx, s, id);
    if (s.stage === 'done') return { state: s };
    if (s.stage === 'gate') {
      if (id !== 'stage') return { state: s };
      // the gate drops: the race starts now, with whatever lean each rider already has
      const state: SnowcrossState = { ...s, stage: 'racing', stageEndsAt: ctx.now + s.cfg.longStopMs, race: { ...s.race, asOf: ctx.now } };
      return { state, deadlines: [{ id: 'tick', at: ctx.now + s.cfg.tickMs }], events: ['🏂 The gate drops!'] };
    }
    return tick(ctx, s);
  },

  // a rider's look is chosen while the instructions are up, and shows on the shared screen as it is chosen
  beforeStart: (action) => (action as { kind?: unknown } | null)?.kind === 'look',

  shiftTime(raw, ms) {
    const s = whole(raw);
    return { ...s, stageEndsAt: s.stageEndsAt + ms, race: shiftRace(s.race, ms), ...(s.graceEndsAt != null ? { graceEndsAt: s.graceEndsAt + ms } : {}), ...(s.event ? { event: shiftEvent(s.event, ms) } : {}) };
  },

  offers(ctx, raw, who) {
    // (asked of everyone many times a second: only a rider in a running race has anything to press)
    if (raw.stage !== 'racing' || !lanes(raw.order).includes(who)) return [];
    const s = whole(raw);
    const i = seat(s, who);
    if (i == null || ctx.now >= s.stageEndsAt) return [];
    const course = courseFor(s);
    const race = advance(s.race, ctx.now, course, s.cfg.slope);
    const me = race.r[i];
    if (me.done) return [];
    const skill = ctx.skill ?? 0.5;
    // a simulated hand: Jump as the lip comes up (a quick hand lands it near the lip, a slow one late or not at all),
    // else the lean the hill ahead asks for
    const j = jumpFor(race, i, course);
    if (j >= 0 && canPop(race, i, ctx.now) && me.pop?.j !== j && me.z == null) {
      const ms = msToLip(race, i, j, ctx.now, course);
      if (ms >= 0 && ms <= 380 + 160 * skill) return [{ kind: 'jump' }];
    }
    const level = handSteer(race, i, course, s.cfg.slope, skill, ctx.rng);
    return level === me.steer ? [] : [{ kind: 'steer', level }];
  },

  projectForPlayer: (raw, pid, now) => {
    const s = whole(raw), my = s.event ? myEvent(s, pid) : undefined;
    return { ...publicView(s, now), me: pid, mySeat: seat(s, pid), ...(my ? { my } : {}) };
  },
  projectForTv: (s, now) => publicView(whole(s), now),
  projectForHost: (s, now) => publicView(whole(s), now),
};

/** The race as it stands at `now`: the screens draw it on from there with the same engine. */
function publicView(s: SnowcrossState, now: number): SnowcrossView {
  const course = courseFor(s);
  const race = s.stage === 'racing' ? advance(s.race, Math.min(now, s.stageEndsAt), course, s.cfg.slope) : s.race;
  return {
    stage: s.stage, stageEndsAt: s.stageEndsAt, seed: s.seed, order: s.order, length: course.length, race, slope: s.cfg.slope,
    looks: s.order.map((id) => s.looks[id] || DEFAULT_LOOK),
    pops: s.order.map((id) => s.pops[id] || null),
    ...(s.graceEndsAt != null ? { graceEndsAt: s.graceEndsAt } : {}), ...(s.winner ? { winner: s.winner } : {}),
    ...(s.event ? { event: eventView(s) } : {}),
  };
}
