// North Pole Snowboard Cross as a team knockout (`captain_teams`): everyone at the table rides, in two teams under
// the duelists, in one game. The bracket rules are bracket.ts; this file runs them on the clock:
//   board    the bracket and the call for the heat on deck. At its end riders whose phones are not in the room
//            do not start: nobody there, the heat is written off and the event moves on; one there, a walkover.
//   gate     the heat's riders in the gate (`gateMs`), then
//   racing   one race on the round's course. It ends when every starter is home, `graceMs` after the first
//            finisher, or at the long stop.
//   result   the heat's order and who is through, as the plan has it (`resultMs`; a walkover `walkoverMs`), then
//            the next board.
// When a round's last heat is in, the next round is seeded at once, so the result on screen already shows it.
// After the final: `done`. The final's winner wins the duel for their team's captain, every member of that team
// earns `rewardBase`, and gold, silver and bronze earn `medalRewards` on top. Pure: no DOM, no clock.
import type { PlayerId } from '../../types';
import type { GameResult, MatchCtx, Transition } from '../contracts';
import { advance, newRace } from '../engines/slope';
import type { Race } from '../engines/slope';
import { dealTeams } from '../engines/teams';
import type { Team } from '../engines/teams';
import { captainTeams } from '../scoring';
import { advancers, drawLots, placings, planFor, podium, rankHeat, seedPairs, seedRoundOne, wholeRound } from './bracket';
import type { BracketEvent, BracketPlan, HeatLine, Lots, PlanRound, Ride, RoundName } from './bracket';
import { courseOf } from './course';
import type { SnowcrossConfig, SnowcrossState } from './snowcross';
import { DEFAULT_LOOK, ROUND_LABEL, SNOWCROSS_ID } from './view';
import type { EventHeatView, MyEventView, MyStatus, SnowcrossEventView } from './view';

/** A heat: seeded (`riders`), then ridden (`lines`; `ms` from the gate drop to its end when there was a race). */
export interface EventHeat { round: number; heat: number; riders: PlayerId[]; lines?: HeatLine[]; walkover?: true; ms?: number }
export interface EventState {
  /** The two teams as dealt (a bot filling in is a member like anyone). */
  teams: Team[];
  plan: BracketPlan;
  lots: Lots;
  /** Every heat ridden so far and every heat seeded, in riding order. */
  heats: EventHeat[];
  /** The heat on deck, on the hill or just ridden: an index into `heats`. */
  at: number;
  /** One course a round, so times within a round compare. */
  seeds: number[];
  /** When the event began (its first call went up). */
  t0: number;
  /** The gate drop of the heat on the hill. */
  startedAt?: number;
  /** Who went through as a fastest loser. */
  lucky?: PlayerId[];
}

export const MEDALS = ['gold', 'silver', 'bronze'] as const;
const LABEL = '🏂 North Pole Snowboard Cross';
export const metres = (n: number) => `${Math.max(1, Math.round(n))} m`;
const list = <T>(raw: unknown): T[] => (Array.isArray(raw) ? raw : raw && typeof raw === 'object' ? Object.values(raw as Record<string, T>) : []);

/** Stored state loses empty lists and zeros: put them back. */
export function wholeEvent(e: EventState): EventState {
  const plan = (e.plan || {}) as Partial<BracketPlan>;
  const { startedAt, ...rest } = e;
  return {
    ...rest,
    teams: list<Team>(e.teams).map((t) => ({ ...t, memberIds: list<PlayerId>(t.memberIds) })),
    plan: { races: plan.races || 0, rounds: list<PlanRound>(plan.rounds).map(wholeRound) },
    lots: e.lots || {},
    heats: list<EventHeat>(e.heats).map((h): EventHeat => ({
      ...h, round: h.round || 0, heat: h.heat || 0, riders: list<PlayerId>(h.riders),
      ...(h.lines ? { lines: list<HeatLine>(h.lines).map((l) => ({ ...l, m: l.m || 0 })) } : {}),
    })),
    at: e.at || 0, seeds: list<number>(e.seeds).map((n) => n || 0), t0: e.t0 || 0, lucky: list<PlayerId>(e.lucky),
    ...(startedAt != null ? { startedAt } : {}),
  };
}
/** The host paused for `ms`: the event's own times, moved on (a heat's lines are lengths of time and stay). */
export function shiftEvent(e: EventState, ms: number): EventState {
  return { ...e, t0: e.t0 + ms, ...(e.startedAt != null ? { startedAt: e.startedAt + ms } : {}) };
}

export const entrantsOf = (e: EventState): PlayerId[] => e.teams.flatMap((t) => t.memberIds);
export const teamOfIn = (e: EventState) => (id: PlayerId): 'A' | 'B' => (e.teams.find((t) => t.memberIds.includes(id))?.teamId ?? 'A');
const roundOf = (e: EventState, h: EventHeat): PlanRound => e.plan.rounds[h.round];
/** "Round one, heat 2", "Semi-final 1", "The final". */
export function heatLabel(e: EventState, h: EventHeat): string {
  const name = roundOf(e, h).name;
  return name === 'final' ? 'The final' : name === 'semi' ? `${ROUND_LABEL.semi} ${h.heat + 1}` : `${ROUND_LABEL.round1}, heat ${h.heat + 1}`;
}
const bracketOf = (e: EventState): BracketEvent => ({
  rounds: e.plan.rounds.map((r, i) => ({ name: r.name, heats: e.heats.filter((h) => h.round === i && h.lines).map((h) => h.lines!) })),
});
const stageAt = (at: number) => [{ id: 'stage', at }];

/** Gold, silver and bronze as Party points: the one place `medalRewards` is read. */
export function eventRewards(medallists: PlayerId[], cfg: Pick<SnowcrossConfig, 'medalRewards'>): { playerId: PlayerId; points: number; reason: string }[] {
  return medallists.slice(0, MEDALS.length).map((playerId, i) => ({ playerId, points: Number(cfg.medalRewards?.[i]) || 0, reason: MEDALS[i] })).filter((r) => r.points > 0);
}

/** The heat at `at` goes on deck until `until`: its riders in their lanes on its round's course. */
function onDeck(s: SnowcrossState, at: number, until: number): SnowcrossState {
  const e = s.event!, h = e.heats[at];
  const { graceEndsAt: _g, winner: _w, ...rest } = s;
  const { startedAt: _s, ...event } = e;
  void _g; void _w; void _s;
  // (the race's event numbers run on through the whole event, so a screen never takes a new heat's first event for an old one)
  const race: Race = { ...newRace(until, s.cfg.slope, h.riders.length), n: s.race.n };
  return { ...rest, stage: 'board', stageEndsAt: until, order: h.riders, seed: e.seeds[h.round] ?? 0, race, pops: {}, event: { ...event, at } };
}

export function createEvent(ctx: MatchCtx, c: SnowcrossConfig): Transition<SnowcrossState> {
  const captains = ctx.duelists || ([ctx.participants[0], ctx.participants[1]] as [PlayerId, PlayerId]);
  const teams = dealTeams({ duelists: captains, participants: ctx.participants, rng: ctx.rng }, c.teams).teams;
  const ids = teams.flatMap((t) => t.memberIds);
  const plan = planFor(ids.length);
  const seeds = plan.rounds.map((_, i) => (c.course != null ? c.course + i : Math.floor(ctx.rng() * 0x7fffffff)));
  const lots = drawLots(ids, ctx.rng);
  const heats: EventHeat[] = seedRoundOne(teams, plan, ctx.rng).map((riders, heat) => ({ round: 0, heat, riders }));
  const { teams: _dealt, ...cfg } = c;
  void _dealt;
  const until = ctx.now + c.firstCallMs;
  const blank: SnowcrossState = { cfg, order: [], seed: 0, stage: 'board', stageEndsAt: until, race: newRace(until, c.slope), looks: {}, pops: {}, event: { teams, plan, lots, heats, at: 0, seeds, t0: ctx.now } };
  return { state: onDeck(blank, 0, until), deadlines: stageAt(until), events: [`🏂 The knockout: ${ids.length} riders, ${plan.races} ${plan.races === 1 ? 'race' : 'races'} to the podium`] };
}

/** How a heat was won, from its lines: by time, by metres when the second did not finish, or how time was called. */
function margin(lines: HeatLine[], length: number): string {
  const [a, b] = lines;
  if (!b || b.dns) return 'a walkover';
  if (a.ms != null && b.ms != null) {
    const gap = (b.ms - a.ms) / 1000;
    return gap === 0 ? 'a dead heat' : `won by ${gap < 0.1 ? 'a nose' : `${gap.toFixed(1)} seconds`}`;
  }
  if (a.ms != null) return `won by ${metres(length - b.m)}`;
  return Math.abs(a.m - b.m) < 1e-6 ? (a.m < 1e-6 ? 'nobody got down the hill' : 'dead level when time was called') : `time was called: ${metres(a.m - b.m)} ahead`;
}

/** The next round's heats, from who went through this one: pairs, across the teams where it can be, rematches last. */
function seedNext(e: EventState, round: number): EventState {
  const lines = e.heats.filter((h) => h.round === round).map((h) => h.lines!);
  const adv = advancers(e.plan.rounds[round], lines, e.lots);
  const ride = (id: PlayerId) => { const l = lines.flat().find((x) => x.id === id)!; return { id, m: l.m, ...(l.ms != null ? { ms: l.ms } : {}) }; };
  const met = (a: PlayerId, b: PlayerId) => e.heats.some((h) => h.riders.includes(a) && h.riders.includes(b));
  const pairs = seedPairs(adv.ids.map(ride), teamOfIn(e), met, e.lots);
  return { ...e, heats: [...e.heats, ...pairs.map((riders, heat): EventHeat => ({ round: round + 1, heat, riders }))], lucky: [...(e.lucky || []), ...adv.lucky] };
}

/** The heat on deck has its result (`lines`). The final ends the event; else the result is shown for `show` ms
 *  (0: not at all) and the next heat is called. */
function closeHeat(ctx: MatchCtx, s: SnowcrossState, lines: HeatLine[], o: { said: string; show: number; ms?: number; walkover?: true }): Transition<SnowcrossState> {
  const e = s.event!, h = e.heats[e.at], round = roundOf(e, h);
  const heats = e.heats.map((x, i): EventHeat => (i === e.at ? { ...x, lines, ...(o.walkover ? { walkover: true as const } : {}), ...(o.ms != null ? { ms: o.ms } : {}) } : x));
  let event: EventState = { ...e, heats };
  if (round.name === 'final') return finishEvent(ctx, { ...s, event }, o.said);
  const ridden = heats.filter((x) => x.round === h.round && x.lines).length;
  if (ridden === round.heats.length) event = seedNext(event, h.round);
  const events = [`🏂 ${heatLabel(e, h)}: ${o.said}`];
  if (o.show > 0) return { state: { ...s, event, stage: 'result', stageEndsAt: ctx.now + o.show }, deadlines: stageAt(ctx.now + o.show), events };
  return call(ctx, { ...s, event }, events);
}

/** The next heat goes on deck. */
function call(ctx: MatchCtx, s: SnowcrossState, events: string[] = []): Transition<SnowcrossState> {
  const until = ctx.now + s.cfg.callMs;
  return { state: onDeck(s, s.event!.at + 1, until), deadlines: stageAt(until), ...(events.length ? { events } : {}) };
}

/** The call is over: whoever is in the room goes to the gate. */
function toGate(ctx: MatchCtx, s: SnowcrossState): Transition<SnowcrossState> {
  const e = s.event!, h = e.heats[e.at];
  const here = h.riders.filter((id) => ctx.connected(id));
  if (here.length < 2) {
    const rides: Ride[] = h.riders.map((id) => (here.includes(id) ? { id, m: 0 } : { id, m: 0, dns: true }));
    return closeHeat(ctx, s, rankHeat(rides, e.lots), here.length ? { said: 'a walkover', show: s.cfg.walkoverMs, walkover: true } : { said: 'nobody started', show: 0 });
  }
  const drop = ctx.now + s.cfg.gateMs;
  // (a lean a phone already has is kept for the drop, in the lane the rider now has)
  const fresh = newRace(drop, s.cfg.slope, here.length);
  const race: Race = { ...fresh, n: s.race.n, r: fresh.r.map((r, i) => ({ ...r, steer: s.race.r[h.riders.indexOf(here[i])]?.steer || 0 })) };
  return { state: { ...s, stage: 'gate', stageEndsAt: drop, order: here, race }, deadlines: stageAt(drop) };
}

/** A deadline came due in the event. */
export function eventDeadline(ctx: MatchCtx, s: SnowcrossState, id: string): Transition<SnowcrossState> {
  const e = s.event!;
  if (s.stage === 'done') return { state: s };
  if (s.stage === 'racing') return eventTick(ctx, s);
  if (id !== 'stage') return { state: s };
  if (s.stage === 'board') return toGate(ctx, s);
  if (s.stage === 'result') return call(ctx, s);
  // the gate drops: the race starts now, with whatever lean each rider already has
  const state: SnowcrossState = { ...s, stage: 'racing', stageEndsAt: ctx.now + s.cfg.longStopMs, race: { ...s.race, asOf: ctx.now }, event: { ...e, startedAt: ctx.now } };
  return { state, deadlines: [{ id: 'tick', at: ctx.now + s.cfg.tickMs }], events: [`🏂 ${heatLabel(e, e.heats[e.at])}: the gate drops!`] };
}

/** Bring the heat's race up to `now`, and call it if it is over. */
export function eventTick(ctx: MatchCtx, s: SnowcrossState): Transition<SnowcrossState> {
  const course = courseOf(s.seed);
  const race = advance(s.race, Math.min(ctx.now, s.stageEndsAt), course, s.cfg.slope);
  let next: SnowcrossState = { ...s, race };
  const home = race.r.filter((r) => r.done).map((r) => r.done!);
  if (home.length && next.graceEndsAt == null) next = { ...next, graceEndsAt: Math.min(...home) + s.cfg.graceMs };
  const over = home.length === race.r.length || (next.graceEndsAt != null && ctx.now >= next.graceEndsAt) || ctx.now >= s.stageEndsAt;
  if (!over) return { state: next, deadlines: [{ id: 'tick', at: Math.min(ctx.now + s.cfg.tickMs, next.graceEndsAt ?? Infinity, s.stageEndsAt) }] };
  const e = s.event!, h = e.heats[e.at], t0 = e.startedAt ?? ctx.now;
  const rides: Ride[] = h.riders.map((id) => {
    const r = race.r[s.order.indexOf(id)];
    return !r ? { id, m: 0, dns: true } : { id, m: Math.min(r.s, course.length), ...(r.done ? { ms: r.done - t0 } : {}) };
  });
  const lines = rankHeat(rides, e.lots);
  return closeHeat(ctx, next, lines, { said: margin(lines, course.length), show: s.cfg.resultMs, ms: ctx.now - t0 });
}

/** The final is in: the duel to the winner's team (dead level between the teams: to the host), places for everyone,
 *  the podium, and the Party points. */
function finishEvent(ctx: MatchCtx, s: SnowcrossState, said: string): Transition<SnowcrossState> {
  const e = s.event!, final = e.heats[e.at], lines = final.lines!, teamOf = teamOfIn(e);
  const [a, b] = lines;
  const level = !!b && (a.dns ? true : !b.dns && (a.ms != null ? a.ms === b.ms : b.ms == null && Math.abs(a.m - b.m) < 1e-6));
  // (team-mates dead level: their team has won whichever of them it was, and the lots drawn at the start split the medals)
  const winner = level && teamOf(a.id) !== teamOf(b.id) ? null : teamOf(a.id);
  const reason = a.dns ? 'nobody started the final' : level ? (winner ? 'team-mates dead level in the final' : 'a dead heat in the final') : `${said} in the final`;
  const bracket = bracketOf(e);
  const medallists = podium(bracket, e.lots);
  const lastRide = (id: PlayerId) => [...e.heats].reverse().find((h) => h.lines?.some((l) => l.id === id))?.lines!.find((l) => l.id === id);
  // (a medallist's note on the ending: the time of the ride that earned the medal, when they finished it)
  const podiumTags: Record<PlayerId, string> = {};
  for (const id of medallists) { const ms = lastRide(id)?.ms; if (ms != null) podiumTags[id] = `${(ms / 1000).toFixed(1)} s`; }
  const raced = e.heats.filter((h) => h.ms != null);
  const metrics = {
    courses: e.seeds, slope: s.cfg.slope.version, races: raced.length, raceMs: raced.map((h) => h.ms!), eventMs: ctx.now - e.t0,
    heats: e.heats.map((h) => h.riders.length), lucky: e.lucky || [], podiumTags,
    teams: e.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, members: t.memberIds })),
  };
  const won = (id: PlayerId) => e.heats.filter((h) => h.lines?.[0]?.id === id && !h.lines[0].dns).length;
  const scored = e.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, members: t.memberIds, credit: Object.fromEntries(t.memberIds.map((id) => [id, won(id)])) }));
  const duelists = ctx.duelists || ([e.teams[0].captainId, e.teams[1].captainId] as [PlayerId, PlayerId]);
  const out = captainTeams({ gameId: SNOWCROSS_ID, instanceId: ctx.instanceId, mode: ctx.mode, duelists, policyVersion: '1', label: LABEL }, scored, winner, reason, s.cfg.rewardBase, metrics);
  const result: GameResult = {
    ...out.result, placements: placings(bracket, e.lots), podium: medallists,
    rewards: [...(out.result.rewards || []), ...eventRewards(medallists, s.cfg)],
  };
  return { state: { ...s, stage: 'done', ...(winner ? { winner: a.id } : {}) }, result, events: [out.event] };
}

// ---- what the screens are told ---------------------------------------------------------------------------

/** Who is through (and who of them as a fastest loser), who is out (and in which round), and who holds the
 *  fastest-loser places as things stand. A rider in one of their heat's `through` places is through at once; one
 *  below them is out at once unless the round has a fastest-loser place they hold. */
function standings(s: SnowcrossState) {
  const e = s.event!;
  const through = new Set<PlayerId>(), lucky = new Set<PlayerId>(), outIn: Record<PlayerId, RoundName> = {}, out: PlayerId[] = [];
  let bestOfRest: PlayerId[] = [];
  e.plan.rounds.forEach((round, i) => {
    const ridden = e.heats.filter((h) => h.round === i && h.lines);
    if (!ridden.length) return;
    const lines = ridden.map((h) => h.lines!), whole = ridden.length === round.heats.length;
    // (the final sends nobody on: its winner stays "through", everyone else in it is out)
    const adv = round.name === 'final' ? { ids: s.winner ? [s.winner] : [], lucky: [] as PlayerId[] } : advancers(round, lines, e.lots);
    // (while the round is being ridden a fastest-loser place is held only by a rider who started)
    const held = whole ? [] : adv.lucky.filter((id) => !lines.flat().some((l) => l.id === id && l.dns));
    if (!whole) bestOfRest = held;
    for (const l of lines.flat()) {
      if (held.includes(l.id)) continue;
      lucky.delete(l.id);
      if (adv.ids.includes(l.id) && (whole || !adv.lucky.includes(l.id))) { through.add(l.id); if (adv.lucky.includes(l.id)) lucky.add(l.id); }
      else { through.delete(l.id); out.push(l.id); outIn[l.id] = round.name; }
    }
  });
  return { through: [...through], lucky: [...lucky], out, outIn, bestOfRest };
}

/** The event for every screen. */
export function eventView(s: SnowcrossState): SnowcrossEventView {
  const e = s.event!, over = s.stage === 'done', cur = e.heats[e.at];
  const teamOf = teamOfIn(e), ids = entrantsOf(e);
  const st = standings(s);
  const rounds = e.plan.rounds.map((round, i) => ({
    name: round.name,
    heats: round.heats.map((_, k): EventHeatView => {
      const at = e.heats.findIndex((h) => h.round === i && h.heat === k), h = e.heats[at];
      if (!h) return { riders: [], state: 'waiting' };
      const live = at === e.at && !over && !h.lines;
      const riding = live && (s.stage === 'gate' || s.stage === 'racing');
      const dns = riding ? h.riders.filter((id) => !s.order.includes(id)) : [];
      return {
        riders: h.riders, state: h.lines ? 'done' : riding ? 'riding' : live ? 'on_deck' : 'waiting',
        ...(h.lines ? { lines: h.lines } : {}), ...(h.walkover ? { walkover: true } : {}), ...(dns.length ? { dns } : {}),
      };
    }),
  }));
  const final = over ? cur.lines : undefined;
  const medallists = over ? podium(bracketOf(e), e.lots) : [];
  return {
    teams: e.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, memberIds: t.memberIds })),
    teamOf: Object.fromEntries(ids.map((id) => [id, teamOf(id)])),
    plan: e.plan, rounds,
    at: over ? null : { round: cur.round, heat: cur.heat },
    roundName: over ? null : roundOf(e, cur).name, heatNo: over ? 0 : cur.heat + 1, heatsInRound: over ? 0 : roundOf(e, cur).heats.length,
    next: over ? [] : e.heats[e.at + 1]?.riders || [],
    lucky: e.lucky || [], bestOfRest: st.bestOfRest, through: st.through, out: st.out, outIn: st.outIn,
    allLooks: Object.fromEntries(ids.map((id) => [id, s.looks[id] || DEFAULT_LOOK])),
    ...(over ? { podium: medallists } : {}),
    ...(final && s.winner ? { winnerTeam: teamOf(s.winner) } : {}),
  };
}

/** Where `pid` stands in the event (undefined: not an entrant). */
export function myEvent(s: SnowcrossState, pid: PlayerId): MyEventView | undefined {
  const e = s.event!;
  if (!entrantsOf(e).includes(pid)) return undefined;
  const st = standings(s), over = s.stage === 'done';
  const mine = e.heats.map((h, at) => ({ h, at })).filter((x) => x.h.riders.includes(pid));
  const coming = over ? undefined : mine.find((x) => !x.h.lines);
  const ridden = [...mine].reverse().find((x) => x.h.lines);
  const line = ridden?.h.lines!.find((l) => l.id === pid);
  const away = coming ? coming.at - e.at : -1;
  const status: MyStatus = st.out.includes(pid) ? 'out'
    : away === 0 && (s.stage === 'gate' || s.stage === 'racing') ? (s.order.includes(pid) ? 'riding' : 'waiting')
    : away === 0 ? 'on_deck'
    : away === 1 ? 'next'
    : st.through.includes(pid) ? (st.lucky.includes(pid) ? 'lucky' : 'through')
    : 'waiting';
  return {
    status, team: teamOfIn(e)(pid),
    ...(st.outIn[pid] ? { outIn: st.outIn[pid] } : {}),
    ...(coming ? { heat: { round: coming.h.round, heat: coming.h.heat }, racesAway: away } : {}),
    ...(ridden && line ? { last: { round: roundOf(e, ridden.h).name, place: line.place, ...(line.ms != null ? { ms: line.ms } : {}), ...(line.dns ? { dns: true } : {}) } } : {}),
  };
}
