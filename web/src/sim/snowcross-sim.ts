// North Pole Snowboard Cross as a team knockout, simulated: whole events played through the real runtime by the
// shared simulator (arena-sim.ts), and what they show for a field of 4 to 16: how long an event is, how long a
// race is by heat size, whether either team is the better one, where the fastest losers come from, how many
// riders do not finish, how often the final is between team-mates, what a bot filling in on a short team wins,
// and what playing one short costs.
//   simulateEvent(...)  one event between two named teams: the winner, the podium, everyone's place, its length
//   measure(...)        many events of one field, summed up
//   report(...)         the tables, as markdown (snowcross-report.ts prints them)
import { placings, podium } from '../core/minigames/snowcross/bracket';
import type { RoundName } from '../core/minigames/snowcross/bracket';
import { eventRewards, wholeEvent } from '../core/minigames/snowcross/event';
import type { SnowcrossState } from '../core/minigames/snowcross/snowcross';
import type { PlayerId } from '../core/types';
import { PEOPLE, said, share, simGame, TABLES } from './arena-sim';
import type { Person, Share } from './arena-sim';

export const SNOWCROSS = 'north_pole_snowboard_cross';
/** An event is given this long of the game's clock before the simulator gives up on it. */
const MAX_MS = 30 * 60_000;

export interface EventHeatSim { round: RoundName; riders: PlayerId[]; order: PlayerId[]; raceMs?: number; finished: number; started: number }
export interface EventSim {
  /** The team that took the duel, and its captain; null when the final was dead level between the teams (the host decides). */
  winnerTeam: 'A' | 'B' | null;
  winningCaptain: PlayerId | null;
  /** Gold, silver, bronze. */
  podium: PlayerId[];
  /** Everyone, ranked from 1. */
  placements: { playerId: PlayerId; rank: number }[];
  /** The Party points the result gave each player (the team's point and the medals). */
  points: Record<PlayerId, number>;
  /** From the first call to the end of the final, in ms of the game's clock. */
  eventMs: number;
  /** It ended by itself (false: the simulator gave up, which is a bug). */
  ended: boolean;
  status: string; reason: string;
  /** Every heat in riding order: who rode, the order they came in, how long the race was (absent: no race), how many started and finished. */
  heats: EventHeatSim[];
  /** Who went through as a fastest loser. */
  lucky: PlayerId[];
}

/** One whole event. `teams`: the two teams by the caller's own ids, each captain first, sizes within one of each
 *  other, 2 to 16 riders in all. `seed`: the same seed and the same people give the same event. `o.people`: who each
 *  rider is (how quick, how sure: arena-sim.ts `Person`; absent: everyone a steady hand). `o.config`: the game's own
 *  settings (the calls, the medals). */
export function simulateEvent(teams: { A: PlayerId[]; B: PlayerId[] }, seed: number,
  o: { people?: (id: PlayerId, team: 'A' | 'B') => Person; config?: Record<string, unknown> } = {}): EventSim {
  // the simulator's seats are p1 (captain A), p2 (captain B), then the rest of A, then the rest of B
  const seats = [teams.A[0], teams.B[0], ...teams.A.slice(1), ...teams.B.slice(1)];
  const mine = new Map(seats.map((id, i) => [`p${i + 1}`, id]));
  const back = (id: PlayerId) => mine.get(id) ?? id;
  const g = simGame({
    gameId: SNOWCROSS, mode: 'captain_teams', players: [teams.A.length, teams.B.length], seed, maxMs: MAX_MS, config: o.config,
    people: (_seat, id, team) => o.people?.(back(id), team === 1 ? 'B' : 'A') ?? PEOPLE.steady,
  });
  const state = g.state as SnowcrossState, e = wholeEvent(state.event!);
  // (the simulator keeps a result's winners and metrics; the podium and the places are the bracket's own sums over the heats)
  const bracket = { rounds: e.plan.rounds.map((r, i) => ({ name: r.name, heats: e.heats.filter((h) => h.round === i && h.lines).map((h) => h.lines!) })) };
  const medallists = g.ended ? podium(bracket, e.lots) : [];
  const points: Record<PlayerId, number> = {};
  for (const id of g.winners) points[back(id)] = state.cfg.rewardBase;
  for (const r of eventRewards(medallists, state.cfg)) points[back(r.playerId)] = (points[back(r.playerId)] || 0) + r.points;
  const heats: EventHeatSim[] = e.heats.filter((h) => h.lines).map((h) => ({
    round: e.plan.rounds[h.round].name, riders: h.riders.map(back), order: h.lines!.map((l) => back(l.id)),
    ...(h.ms != null ? { raceMs: h.ms } : {}), finished: h.lines!.filter((l) => l.ms != null).length, started: h.lines!.filter((l) => !l.dns).length,
  }));
  return {
    winnerTeam: g.winner, winningCaptain: g.winner === 'A' ? teams.A[0] : g.winner === 'B' ? teams.B[0] : null,
    podium: medallists.map(back),
    placements: g.ended ? placings(bracket, e.lots).map((p) => ({ playerId: back(p.playerId), rank: p.rank })) : [],
    points, eventMs: (g.metrics as { eventMs?: number }).eventMs ?? g.ms, ended: g.ended, status: g.status, reason: g.reason, heats, lucky: (e.lucky || []).map(back),
  };
}

// ---- many events -----------------------------------------------------------------------------------------

const idsOf = (team: 'a' | 'b', n: number) => Array.from({ length: n }, (_, i) => `${team}${i + 1}`);
/** A field by the two teams' sizes. `bot`: the last rider of team B is a bot filling in (a steady, middling hand,
 *  whoever else is at the table). */
export interface Field { a: number; b: number; bot?: boolean; table?: keyof typeof TABLES; config?: Record<string, unknown> }
export interface Measured {
  field: Field; games: number; all: EventSim[];
  /** Events the simulator gave up on. */
  stuck: number;
  /** The event's length in seconds: the tenth, the middle and the ninetieth in a hundred. */
  secs: [number, number, number];
  /** Team A took it, team B took it, the host was left to decide. */
  a: Share; b: Share; none: Share;
  /** A race's length in seconds by how many started (2, 3, 4): [tenth, middle, ninetieth], and how many races. */
  race: Record<number, { secs: [number, number, number]; n: number }>;
  /** Of the fastest losers, the share that came from a heat of each size, beside the share of all round-one losers in heats of that size. */
  lucky: Record<number, { got: Share; losers: number }>;
  /** Starters who were not home when their race was called. */
  dnf: Share;
  /** Finals between two riders of one team. */
  mates: Share;
  /** With a bot: it took a medal; it took gold. */
  botMedal?: Share; botGold?: Share;
}
const at = (sorted: number[], q: number) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))] ?? 0;
const spread = (xs: number[]): [number, number, number] => { const s = [...xs].sort((x, y) => x - y); return [at(s, 0.1), at(s, 0.5), at(s, 0.9)]; };

/** `games` events of one field, from seeds `from`, `from + 1`, ... Both teams are the same people in the same order
 *  (the captain first), as arena-sim.ts deals a named table. */
export function measure(field: Field, games: number, from = 1): Measured {
  const A = idsOf('a', field.a), B = idsOf('b', field.b), bot = field.bot ? B[B.length - 1] : undefined;
  const table = TABLES[field.table ?? 'family'].map((n): Person => PEOPLE[n]);
  const people = (id: PlayerId) => (id === bot ? PEOPLE.steady : table[(Number(id.slice(1)) - 1) % table.length]);
  const all = Array.from({ length: games }, (_, i) => simulateEvent({ A, B }, from + i, { people, config: field.config }));
  const count = (f: (e: EventSim) => boolean) => all.filter(f).length;
  const races = all.flatMap((e) => e.heats.filter((h) => h.raceMs != null));
  const race: Measured['race'] = {};
  for (const n of [2, 3, 4]) { const of = races.filter((h) => h.started === n); if (of.length) race[n] = { secs: spread(of.map((h) => h.raceMs! / 1000)), n: of.length }; }
  // where the fastest losers come from: the heat of round one each rode, by its size
  const lucky: Measured['lucky'] = {};
  const luckyOf = all.flatMap((e) => e.lucky.map((id) => e.heats.find((h) => h.round === 'round1' && h.riders.includes(id))?.riders.length ?? 0));
  const loserOf = all.filter((e) => e.lucky.length).flatMap((e) => e.heats.filter((h) => h.round === 'round1').flatMap((h) => h.riders.slice(1).map(() => h.riders.length)));
  for (const n of [2, 3, 4]) if (loserOf.includes(n)) lucky[n] = { got: share(luckyOf.filter((x) => x === n).length, luckyOf.length), losers: loserOf.filter((x) => x === n).length / loserOf.length };
  const started = races.reduce((s, h) => s + h.started, 0), home = races.reduce((s, h) => s + h.finished, 0);
  const side = (id: PlayerId) => id[0];
  const final = (e: EventSim) => e.heats[e.heats.length - 1];
  return {
    field, games, all, stuck: count((e) => !e.ended), secs: spread(all.map((e) => e.eventMs / 1000)),
    a: share(count((e) => e.winnerTeam === 'A'), games), b: share(count((e) => e.winnerTeam === 'B'), games), none: share(count((e) => !e.winnerTeam), games),
    race, lucky, dnf: share(started - home, started),
    mates: share(count((e) => !!final(e) && final(e).round === 'final' && new Set(final(e).riders.map(side)).size === 1), games),
    ...(bot ? { botMedal: share(count((e) => e.podium.includes(bot)), games), botGold: share(count((e) => e.podium[0] === bot), games) } : {}),
  };
}

const s0 = (n: number) => n.toFixed(0);
const three = (x: [number, number, number]) => `${s0(x[1])} (${s0(x[0])} to ${s0(x[2])})`;
const mins = (secs: number) => `${Math.floor(secs / 60)}:${String(Math.round(secs % 60)).padStart(2, '0')}`;
const pc = (x: number) => `${Math.round(x * 100)}%`;

/** The tables, as markdown. `games` events a field; `table`: the people (arena-sim.ts `TABLES`). */
export function report(games: number, table: keyof typeof TABLES = 'family', log: (line: string) => void = () => {}): string {
  const out: string[] = [];
  const say = (line = '') => { out.push(line); log(line); };
  say(`# North Pole Snowboard Cross: the team knockout, simulated (${games} events a field, a ${table} table)`);
  say('Both teams are the same people in the same order. Seconds are of the game\'s clock: the first call (9 s), then for each heat the gate (3.5 s), the race, its result (5 s) and the next call (7 s). A share is given with its 95% interval.');
  say();
  say('## The event by field size (even teams, or one short where the field is odd)');
  say();
  say('| riders | teams | races | event, min:s middle (10th to 90th) | event, s | team A wins | host decides | final between team-mates | did not finish |');
  say('|---|---|---|---|---|---|---|---|---|');
  const natural: Measured[] = [];
  for (let n = 4; n <= 16; n++) {
    const m = measure({ a: Math.ceil(n / 2), b: Math.floor(n / 2), table }, games, 1000 * n);
    natural.push(m);
    const races = m.all[0]?.heats.length ?? 0;
    say(`| ${n} | ${m.field.a} v ${m.field.b} | ${races} | ${mins(m.secs[1])} (${mins(m.secs[0])} to ${mins(m.secs[2])}) | ${three(m.secs)} | ${said(m.a)} | ${pc(m.none.p)} | ${said(m.mates)} | ${said(m.dnf)} |${m.stuck ? ` ${m.stuck} STUCK` : ''}`);
  }
  say();
  say('## A race by how many start');
  say();
  say('| starters | races | seconds, middle (10th to 90th) |');
  say('|---|---|---|');
  for (const k of [2, 3, 4]) {
    const secs = natural.flatMap((m) => m.all.flatMap((e) => e.heats.filter((h) => h.raceMs != null && h.started === k).map((h) => h.raceMs! / 1000)));
    if (secs.length) say(`| ${k} | ${secs.length} | ${three(spread(secs))} |`);
  }
  say();
  say('## Where the fastest loser comes from (fields whose round one has heats of two sizes and a fastest-loser place)');
  say('"Fair share" is the share of round-one losers who rode a heat of that size: a size whose losers go through more often than that is the easier way in.');
  say();
  say('| riders | round one | heat of | fastest losers from it | fair share |');
  say('|---|---|---|---|---|');
  for (const m of natural) {
    const sizes = Object.keys(m.lucky).map(Number);
    if (sizes.length < 2) continue;
    const r1 = m.all[0].heats.filter((h) => h.round === 'round1').map((h) => h.riders.length).join(', ');
    for (const k of sizes) say(`| ${m.field.a + m.field.b} | ${r1} | ${k} | ${said(m.lucky[k].got)} | ${pc(m.lucky[k].losers)} |`);
  }
  say();
  say('## One short: the smaller team plays as it is, or takes a bot (a steady, middling hand)');
  say();
  say('| people | one short: teams | short team wins | with a bot: teams | short team (with its bot) wins | the bot takes a medal | the bot takes gold | a medal by chance |');
  say('|---|---|---|---|---|---|---|---|');
  for (let n = 5; n <= 15; n += 2) {
    const short = natural.find((m) => m.field.a + m.field.b === n)!;
    const bot = measure({ a: Math.ceil(n / 2), b: Math.ceil(n / 2), bot: true, table }, games, 1000 * n + 500);
    say(`| ${n} | ${short.field.a} v ${short.field.b} | ${said(short.b)} | ${bot.field.a} v ${bot.field.b} | ${said(bot.b)} | ${said(bot.botMedal!)} | ${said(bot.botGold!)} | ${pc(3 / (n + 1))} |`);
  }
  return out.join('\n');
}
