// Mini-game outcomes for the points model (sim/points.ts). A whole night has dozens of phone games, and playing
// each press of each would take minutes a night, so a night draws each game's ending from a pool of real ones:
// `simGame` (sim/arena-sim.ts) plays the registered game, the room's own code and all, 40 to 80 times for each way
// it comes up (the game, its mode, how many play or the two teams' sizes), the first time a night asks for it.
// A drawn ending is the game's own `GameResult` (who won, the places, the rewards it recommends) with the pool's
// seats dealt onto the people really playing: which side is whose is tossed, everyone else is shuffled, and a bot
// filling in on a short team takes one of its team's seats. Nothing here knows a reward rule: the points are the
// ones the game's own result carries.
import type { GameResult, MatchMode } from '../core/minigames/contracts';
import { checkAssignment } from '../core/minigames/engines/teams';
import type { ArenaInstance } from '../core/minigames/runtime';
import { rng as makeRng, shuffle } from '../core/rng';
import type { Rng } from '../core/rng';
import type { PlayerId } from '../core/types';
import { PEOPLE, simGame, TABLES } from './arena-sim';
import type { Person } from './arena-sim';
import type { OutcomeGenerator, WhatIfGame } from './points';
import { simulateEvent, SNOWCROSS } from './snowcross-sim';

/** One ending in a pool: the result as the game gave it (seats `p1`, `p2`, ...), and its teams when it has them. */
export interface Pooled { result: GameResult; teams: [PlayerId[], PlayerId[]] | null; ids: PlayerId[] }

export interface PoolOptions {
  /** Endings kept for each way a game comes up. */
  size?: number;
  /** Who plays the pooled games (sim/arena-sim.ts: a table's name or a list). A mixed table by default: places and
   *  survivors come out as they do with people of different speeds. Both sides are dealt the same people. */
  people?: keyof typeof TABLES | Person[];
  /** The first seed of each pool. */
  from?: number;
}

/** How the room's game comes up: what a pool is kept for. */
export interface PoolKey { gameId: string; mode: MatchMode; players: number | [number, number] }
const keyOf = (k: PoolKey) => `${k.gameId}|${k.mode}|${Array.isArray(k.players) ? k.players.join('v') : k.players}`;

export class Pool {
  readonly size: number;
  private readonly people: NonNullable<PoolOptions['people']>;
  private readonly from: number;
  private readonly kept = new Map<string, Pooled[]>();
  /** Games that never ended by themselves and were left out, by key (a simulator giving up, not a result). */
  readonly stuck: Record<string, number> = {};
  /** How long each pool took to play, in ms, by key. */
  readonly builtMs: Record<string, number> = {};

  constructor(o: PoolOptions = {}) {
    this.size = o.size ?? 60;
    this.people = o.people ?? 'family';
    this.from = o.from ?? 5000;
  }

  /** Every ending kept for `k` (played now if this is the first time it is asked for). */
  all(k: PoolKey): Pooled[] {
    const key = keyOf(k);
    const had = this.kept.get(key);
    if (had) return had;
    const t0 = Date.now();
    const out: Pooled[] = [];
    for (let i = 0; i < this.size; i++) {
      const g = simGame({ gameId: k.gameId, mode: k.mode, players: k.players, seed: this.from + i, people: this.people });
      if (!g.result) { this.stuck[key] = (this.stuck[key] || 0) + 1; continue; }
      const n = Array.isArray(k.players) ? k.players[0] + k.players[1] : k.mode === 'direct_duel' ? 2 : k.players;
      out.push({ result: g.result, teams: g.teams, ids: Array.from({ length: n }, (_, j) => `p${j + 1}`) });
    }
    if (!out.length) throw new Error(`points pool: no game of ${key} ended`);
    this.builtMs[key] = Date.now() - t0;
    this.kept.set(key, out);
    return out;
  }

  /** One ending for the game in the room's arena, dealt onto the people playing it. */
  draw(a: ArenaInstance, rng: Rng): GameResult {
    const deal = seatsFor(a, rng);
    const all = this.all(deal.key);
    const one = all[Math.floor(rng() * all.length)];
    return mapResult(one.result, deal.seat, a.instanceId);
  }

  keys(): string[] { return [...this.kept.keys()]; }
}

/** The two teams of the game in the arena (the first is the first duelist's), or null when it has none. */
export function teamsOf(a: ArenaInstance): [PlayerId[], PlayerId[]] | null {
  if (a.mode !== 'captain_teams') return null;
  const deal = checkAssignment((a.config as { teams?: unknown } | null)?.teams, a.duelists);
  return deal ? [deal.teams[0].memberIds, deal.teams[1].memberIds] : null;
}

/** Which pool the game in the arena draws from, and which of the pool's seats is which of its players. */
export function seatsFor(a: ArenaInstance, rng: Rng): { key: PoolKey; seat: Record<PlayerId, PlayerId> } {
  const seat: Record<PlayerId, PlayerId> = {};
  const d = a.duelists;
  const teams = teamsOf(a);
  if (teams && d) {
    // which captain gets the pool's first side is tossed; the crews are shuffled onto their own team's seats
    const flip = rng() < 0.5;
    const [first, second] = flip ? [teams[1], teams[0]] : [teams[0], teams[1]];
    const captain = (t: PlayerId[]) => (t.includes(d[0]) ? d[0] : d[1]);
    const crew = (t: PlayerId[]) => shuffle(t.filter((id) => id !== captain(t)), rng);
    seat.p1 = captain(first); seat.p2 = captain(second);
    // (sim/arena-sim.ts seats a team game as p1, p2, then the first team's crew, then the second's)
    [...crew(first), ...crew(second)].forEach((id, i) => { seat[`p${i + 3}`] = id; });
    return { key: { gameId: a.gameId, mode: a.mode, players: [first.length, second.length] }, seat };
  }
  if (d) {
    const flip = rng() < 0.5;
    seat.p1 = d[flip ? 1 : 0]; seat.p2 = d[flip ? 0 : 1];
    shuffle(a.participants.filter((id) => !d.includes(id)), rng).forEach((id, i) => { seat[`p${i + 3}`] = id; });
    return { key: { gameId: a.gameId, mode: a.mode, players: a.participants.length }, seat };
  }
  shuffle(a.participants, rng).forEach((id, i) => { seat[`p${i + 1}`] = id; });
  return { key: { gameId: a.gameId, mode: a.mode, players: a.participants.length }, seat };
}

/** A pooled result with every seat renamed to the player sitting in it (its metrics are the pooled game's own and
 *  are left behind: nothing in the room reads them to settle a duel or pay a point). */
export function mapResult(res: GameResult, seat: Record<PlayerId, PlayerId>, instanceId: string): GameResult {
  const to = (id: PlayerId): PlayerId => {
    const real = seat[id];
    if (real == null) throw new Error(`points pool: no player for seat ${id}`);
    return real;
  };
  const out: GameResult = {
    gameId: res.gameId, instanceId, status: res.status, mode: res.mode, reason: res.reason,
    winners: (res.winners || []).map(to), losers: (res.losers || []).map(to),
    ...(res.scoringPolicyVersion ? { scoringPolicyVersion: res.scoringPolicyVersion } : {}),
  };
  if (res.duel) {
    out.duel = {
      duelists: [to(res.duel.duelists[0]), to(res.duel.duelists[1])],
      ...(res.duel.winningDuelistId ? { winningDuelistId: to(res.duel.winningDuelistId) } : {}),
      ...(res.duel.losingDuelistId ? { losingDuelistId: to(res.duel.losingDuelistId) } : {}),
      ...(res.duel.resolutionReason ? { resolutionReason: res.duel.resolutionReason } : {}),
    };
  }
  if (res.placements) out.placements = res.placements.map((p) => ({ ...p, playerId: to(p.playerId) }));
  if (res.performance) out.performance = res.performance.map((p) => ({ ...p, playerId: to(p.playerId) }));
  if (res.rewards) out.rewards = res.rewards.map((r) => ({ ...r, playerId: to(r.playerId) }));
  return out;
}

// ---- the snowboard knockout: whole events ------------------------------------------------------------------

/** A field the knockout comes up with: the two teams' sizes, and whether team B's last rider is a bot filling in. */
export interface EventKey { a: number; b: number; bot: boolean }
/** One event in a pool, by its own seats (`a1`, `a2`, ... and `b1`, `b2`, ...; captains first): the team that took
 *  the duel (null: dead level between the teams in the final, the host decides) and gold, silver, bronze. */
export interface PooledEvent { winnerTeam: 'A' | 'B' | null; podium: PlayerId[] }
/** The bot filling in on a short team, as an event's podium names it. It is not at the table and is paid nothing. */
export const EVENT_BOT = 'fill_bot';
/** The most riders the event holds (the game's own `maxPlayers`). */
export const EVENT_HOLDS = 16;
const eventKey = (k: EventKey) => `${SNOWCROSS}|${k.a}v${k.b}${k.bot ? '|bot' : ''}`;
const seatIds = (team: 'a' | 'b', n: number) => Array.from({ length: n }, (_, i) => `${team}${i + 1}`);

/** Real simulated events of North Pole Snowboard Cross's team knockout (`simulateEvent`, sim/snowcross-sim.ts), kept
 *  by field and played the first time a night asks for one. The riders are the table's people, as many as ride, and
 *  each event seats them afresh (`seated`): no seat, and so neither captain, is the same hand every time. A bot is a
 *  steady, middling hand in the short team's last seat. */
export class EventPool {
  readonly size: number;
  private readonly table: Person[];
  private readonly from: number;
  private readonly kept = new Map<string, PooledEvent[]>();
  /** Events the simulator gave up on, left out, by field. */
  readonly stuck: Record<string, number> = {};
  /** How long each field's events took to play, in ms. */
  readonly builtMs: Record<string, number> = {};

  constructor(o: PoolOptions = {}) {
    this.size = o.size ?? 100;
    const people = o.people ?? 'family';
    this.table = typeof people === 'string' ? TABLES[people].map((n) => PEOPLE[n]) : people;
    this.from = o.from ?? 7000;
  }

  /** Who rides in each seat of a field's `i`th event: the table's people in order, as many as there are riders (a
   *  bigger field goes round the table again), dealt onto the seats by the event's own shuffle. The bot's seat is the
   *  bot's. */
  seated(k: EventKey, i: number): Record<PlayerId, Person> {
    const A = seatIds('a', k.a), B = seatIds('b', k.b), bot = k.bot ? B[B.length - 1] : undefined;
    const seats = [...A, ...B].filter((id) => id !== bot);
    const dealt = shuffle(seats.map((_, j) => this.table[j % this.table.length]), makeRng((Math.imul(this.seedOf(k, i), 2654435761) >>> 0) || 1));
    return { ...Object.fromEntries(seats.map((id, j) => [id, dealt[j]])), ...(bot ? { [bot]: PEOPLE.steady } : {}) };
  }
  private seedOf(k: EventKey, i: number): number { return this.from + 1000 * (k.a + k.b) + (k.bot ? 500 : 0) + i; }

  /** Every event kept for a field (played now if this is the first time it is asked for). */
  all(k: EventKey): PooledEvent[] {
    const key = eventKey(k);
    const had = this.kept.get(key);
    if (had) return had;
    const t0 = Date.now();
    const A = seatIds('a', k.a), B = seatIds('b', k.b);
    const out: PooledEvent[] = [];
    for (let i = 0; i < this.size; i++) {
      const who = this.seated(k, i);
      const e = simulateEvent({ A, B }, this.seedOf(k, i), { people: (id) => who[id] });
      if (!e.ended) { this.stuck[key] = (this.stuck[key] || 0) + 1; continue; }
      out.push({ winnerTeam: e.winnerTeam, podium: e.podium });
    }
    if (!out.length) throw new Error(`points pool: no event of ${key} ended`);
    this.builtMs[key] = Date.now() - t0;
    this.kept.set(key, out);
    return out;
  }

  /** How one event ends for the people really in it, as the room would deal it: even teams ride as they are (which
   *  is the pool's team A is tossed), and a team one short takes a bot (runtime.ts `withBot`), so the short team is
   *  the pool's team with the bot. Which duelist captains the full team is the room's own deal (`assignTeams` gives
   *  the first duelist the odd rider). The captains take the captains' seats and each crew is shuffled onto its own
   *  team's. A bot on the podium keeps its place and nobody is paid for it; a final dead level between the teams is
   *  the host's to decide (a coin here) and pays no team. */
  readonly generate: OutcomeGenerator = (_participants, teams, rng) => {
    const [n0, n1] = [teams[0].length, teams[1].length];
    if (Math.abs(n0 - n1) > 1) throw new Error(`points pool: teams of ${n0} and ${n1}`);
    const bot = n0 !== n1;
    const flip = bot ? n0 < n1 : rng() < 0.5;            // the pool's team A is the first team unless flipped
    const [first, second] = flip ? [teams[1], teams[0]] : [teams[0], teams[1]];
    const seat: Record<PlayerId, PlayerId> = {};
    [first[0], ...shuffle(first.slice(1), rng)].forEach((id, i) => { seat[`a${i + 1}`] = id; });
    [second[0], ...shuffle(second.slice(1), rng)].forEach((id, i) => { seat[`b${i + 1}`] = id; });
    if (bot) seat[`b${first.length}`] = EVENT_BOT;
    const all = this.all({ a: first.length, b: first.length, bot });
    const one = all[Math.floor(rng() * all.length)];
    const podium = one.podium.map((id) => { if (seat[id] == null) throw new Error(`points pool: no player for seat ${id}`); return seat[id]; });
    const fill = bot ? { bot: EVENT_BOT } : {};
    if (!one.winnerTeam) return { winnerDuelist: teams[rng() < 0.5 ? 0 : 1][0], podium, teamMembers: [], hostDecided: true, ...fill };
    const won = one.winnerTeam === 'A' ? first : second;
    return { winnerDuelist: won[0], podium, teamMembers: [...won], ...fill };
  };

  keys(): string[] { return [...this.kept.keys()]; }
}

/** North Pole Snowboard Cross's team knockout on the wheel as one more choice, ended by real simulated events. Its
 *  medal points are laid over the nights (`withMedals`), so every medal table is compared on the same nights. */
export const snowboardEvent = (events: EventPool): WhatIfGame => ({ name: 'North Pole Snowboard Cross (what-if)', generate: events.generate, maxPlayers: EVENT_HOLDS });
