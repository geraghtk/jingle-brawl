// The Great Gift Conveyor. The two duelists captain opposing teams (the experience deals everyone else
// out: engines/teams.ts). Each team has a conveyor on the TV (engines/belt.ts): unfinished toys roll along
// it past four stations (PARTS: base, body, sides, top). A toy is one of four kinds (KINDS: bear, robot,
// train, car); what fits at a station depends only on the kind of the piece. Every player works a station
// from their phone: as a toy passes, fit one of the three pieces on offer (the right kind's and two
// others) before it has gone by. At the end of the belt a toy with every piece right goes on the sleigh;
// one with every piece on but one or more wrong is a creature (kept, named, and it still counts as a
// reject); one with a piece missing goes in the bin. Now and then a raccoon rides the belt: shoo it off at
// any station, or it makes off with a toy. Every so often the order is a boss: a mix on purpose, worth two.
//   Speed: each belt runs faster the more its own team has delivered (so the team in front has the
//   harder belt), and both creep up as the round goes on.
//   Fair: both teams get the same orders in the same order (kinds, choices and bosses), and the same stations.
//   Won: first to the quota (a dead heat: fewer rejects, else overtime); at the bell, more toys; level, overtime
//   (the first to get ahead); still level, fewer rejects; still level, the host decides. The winning captain wins the duel.
//   The parade: once it is decided, if anyone made a creature the room votes for the funniest (`parade`, `voteMs`);
//   its builders earn a Party point each. The vote never changes who won.
//   Rewards: a recommendation only (the experience applies it): a flat point to the winning team, one more to each
//   builder of the creature the room voted funniest.
import { crewFor as jobCrews, mayWork as jobOpen } from '../engines/roles';
import type { Rng } from '../../rng';
import type { PlayerId } from '../../types';
import type { GameDefinition, GameResult, MatchCtx, Transition } from '../contracts';
import { atSpeed, BELT_VERSION, evenZones, newBelt, next, nextAt, wholeBelt, zoneOf } from '../engines/belt';
import type { Belt, BeltItem, Zone } from '../engines/belt';
import { bellAndTick, dealTeams, myTeamOf, ringBell, teamIndexOf } from '../engines/teams';
import type { TeamAssignment } from '../engines/teams';
import { captainTeams } from '../scoring';
import type { ConveyorCreatureView, ConveyorView } from './view';
import { ADJECTIVE, ALLEGEDLY, KIND_WORD, MUDDLE, NICKNAME, TITLE } from './words';

/** The kinds of toy. A kind is stored as its index in this list. */
export const KINDS = ['bear', 'robot', 'train', 'car'] as const;
export type ToyKind = (typeof KINDS)[number];
/** The stations along the belt, in the order a toy passes them: one piece each, whatever the kind. */
export const PARTS = ['base', 'body', 'sides', 'top'] as const;
export type PartKind = (typeof PARTS)[number];
/** The top station (a creature with the wrong top gets a title). */
export const TOP = 3;
/** How many pieces a station offers to choose from (the right one and others, each a different kind). */
export const VARIANTS = 3;
/** The newest creatures each team keeps. */
export const KEEP_CREATURES = 8;
/** The most creatures in the parade. */
export const PARADE = 4;
const NONE = -1;                 // a piece not fitted yet (a null would vanish from stored state)

/** An order: its kind, what each station should get, the pieces each offers, a boss, a raccoon. `mixed`: the same toy
 *  asking for one other kind's piece on purpose, used instead when the belt's level makes the mix share (`mixShare`)
 *  pass `mixAt`. Both are drawn when the orders are made, so both teams at the same level get the same toy. */
export interface Order { kind: number; want: number[]; choices: number[][]; boss: boolean; stowaway: boolean; mixed: { want: number[]; choices: number[][] }; mixAt: number }
/** A toy on the belt: its kind, what its order wants at each station (a boss's differs at one), the three pieces each
 *  station offers, what has been fitted (NONE: nothing yet) and who fitted it. A stowaway is no toy at all. */
export interface Toy { n: number; kind: number; want: number[]; choices: number[][]; boss: boolean; fitted: number[]; by: PlayerId[]; stowaway: boolean }
/** A toy that reached the end with every piece on and at least one wrong: what it was meant to be, what went on
 *  it and who fitted each piece, how many are wrong, its name, and when it came off the belt. */
export interface Creature { id: string; teamId: 'A' | 'B'; kind: number; boss: boolean; want: number[]; fitted: number[]; by: PlayerId[]; wrong: number; name: string; at: number }

export interface ConveyorConfig {
  quota: number; roundMs: number; overtimeMs: number;
  /** Belt lengths a second at level 0, and how much faster each level is (a share of that). */
  baseSpeed: number; speedStep: number; maxLevel: number;
  /** A belt goes up a level for every so many toys ITS team has delivered, and both go up one every so long. */
  perLevel: number; timeLevelMs: number;
  /** How far apart toys enter (belt lengths), and how wide a station's reach is. */
  gap: number; zone: number;
  stowawayChance: number; rewardBase: number;
  /** Every so many orders is a boss (never one of the first three); 0: none. */
  bossEvery: number;
  /** How long the room has to vote in the creature parade. */
  voteMs: number;
  /** A simulated hand fits a wrong piece with this chance at the top skill, and this much more (times
   *  (1 - skill) squared) below it. No skill given: it never does. */
  slipChance: number; slipSpread: number;
  /** The share of ordinary orders that ask for a mix: none at level 0, this much more each level, up to the cap. */
  mixStep: number; mixCap: number;
  teams?: TeamAssignment;                      // the experience's deal (else the game deals, balanced)
}
export const DEFAULTS: ConveyorConfig = {
  quota: 8, roundMs: 90_000, overtimeMs: 20_000, baseSpeed: 0.1, speedStep: 0.14, maxLevel: 7, perLevel: 2, timeLevelMs: 25_000,
  gap: 0.36, zone: 0.17, stowawayChance: 0.14, rewardBase: 1, bossEvery: 6, voteMs: 10_000, slipChance: 0.06, slipSpread: 0.3, mixStep: 0.12, mixCap: 0.6,
};

export interface TeamState {
  teamId: 'A' | 'B'; captainId: PlayerId; members: PlayerId[];
  /** Who works each station (by PARTS): a small team's players take several, a big team shares. */
  crew: PlayerId[][];
  belt: Belt<Toy>;
  delivered: number; rejected: number; stolen: number;
  /** Creatures made in all, and the newest few (KEEP_CREATURES). */
  made: number; creatures: Creature[];
  credit: Record<PlayerId, number>;            // contribution: a share of each delivered toy, and raccoons shooed
}
/** The creature parade: when the vote closes, who is in it, each voter's pick, why the game was won; `top`, once it is over. */
export interface Parade { endsAt: number; candidates: string[]; votes: Record<PlayerId, string>; reason: string; top?: string }
export interface ConveyorState {
  cfg: ConveyorConfig;
  stage: 'running' | 'overtime' | 'parade' | 'done';
  startedAt: number;
  endsAt: number;
  orders: Order[];
  teams: [TeamState, TeamState];
  winner?: 'A' | 'B' | null;
  parade?: Parade;
}

export type ConveyorAction = { kind: 'fit'; toy: string; variant: number } | { kind: 'shoo'; toy: string } | { kind: 'vote'; creature: string };

const int = (rng: Rng, n: number) => Math.floor(rng() * n);
function shuffle<T>(rng: Rng, xs: T[]): T[] {
  const out = [...xs];
  for (let i = out.length - 1; i > 0; i--) { const j = int(rng, i + 1); [out[i], out[j]] = [out[j], out[i]]; }
  return out;
}
/** The pieces a station offers when `right` is the one that fits: it and VARIANTS - 1 other kinds, shuffled. */
const choicesFor = (rng: Rng, right: number): number[] => shuffle(rng, [right, ...shuffle(rng, KINDS.map((_, i) => i).filter((i) => i !== right)).slice(0, VARIANTS - 1)]);

/** The orders, drawn once: both teams work the same ones in the same order (kinds, choices, bosses and raccoons). */
export function makeOrders(rng: Rng, count: number, stowawayChance: number, bossEvery = 0): Order[] {
  return Array.from({ length: count }, (_, i) => {
    const kind = int(rng, KINDS.length);
    const boss = bossEvery > 0 && i >= 3 && (i + 1) % bossEvery === 0;   // never the first three: the table is still learning
    const want = PARTS.map(() => kind);
    // a boss asks for a mix on purpose: one station takes another kind's piece
    const other = () => (kind + 1 + int(rng, KINDS.length - 1)) % KINDS.length;
    if (boss) want[int(rng, PARTS.length)] = other();
    const choices = want.map((w) => choicesFor(rng, w));
    const stowaway = !boss && i > 1 && rng() < stowawayChance;           // never the first two: the table is still finding its stations
    // the same toy as a mix (a faster belt asks for more of them), and where its share has to be for it to be used
    const odd = int(rng, PARTS.length), oddKind = other();
    const mixed = boss ? { want, choices } : { want: want.map((w, k) => (k === odd ? oddKind : w)), choices: choices.map((c, k) => (k === odd ? choicesFor(rng, oddKind) : c)) };
    return { kind, want, choices, boss, stowaway, mixed, mixAt: rng() };
  });
}

/** A creature's name, from what it was meant to be and what went on it (`want`: what each station should have
 *  had; a boss's differs from its kind at one). The words are in words.ts. Never empty, never long. */
export function creatureName(meant: number, fitted: number[], want: number[] = fitted.map(() => meant)): string {
  const m = KINDS[meant] ?? KINDS[0];
  const wrong = fitted.map((f, k) => (f !== NONE && KINDS[f] && f !== want[k] ? k : -1)).filter((k) => k >= 0);
  if (!wrong.length) return KIND_WORD[m];
  if (wrong.length === PARTS.length) return ALLEGEDLY[m];
  const kinds = [...new Set(wrong.map((k) => fitted[k]))];
  if (kinds.length > 1) return MUDDLE[m];
  const got = KINDS[kinds[0]];
  return wrong.includes(TOP) ? `${TITLE[got]} the ${KIND_WORD[m]}` : `The ${ADJECTIVE[got]} ${NICKNAME[m]}`;
}

const list = <T>(x: T[] | undefined): T[] => x || [];
/** The share of ordinary orders a belt at `level` turns into a mix. */
export const mixShare = (c: Pick<ConveyorConfig, 'mixStep' | 'mixCap'>, level: number): number => Math.min(c.mixCap, c.mixStep * Math.max(0, level));
/** Order `o` as a belt at `level` gets it: plain, or (when the level's mix share passes its own number) its mix. */
export function orderAt(c: Pick<ConveyorConfig, 'mixStep' | 'mixCap'>, o: Order, level: number): { want: number[]; choices: number[][] } {
  return !o.boss && o.mixed && mixShare(c, level) > o.mixAt ? o.mixed : { want: o.want, choices: o.choices };
}

/** Stored state drops empty objects and lists, and nulls: put them back. */
function whole(s: ConveyorState): ConveyorState {
  return {
    ...s, orders: list(s.orders),
    teams: s.teams.map((t) => {
      const belt = wholeBelt(t.belt);
      return {
        ...t, credit: t.credit || {}, crew: PARTS.map((_, k) => t.crew?.[k] || []), made: t.made || 0,
        creatures: list(t.creatures).map((c) => ({ ...c, boss: !!c.boss, want: list(c.want), fitted: list(c.fitted), by: PARTS.map((_, k) => c.by?.[k] || '') })),
        belt: { ...belt, items: belt.items.map((it) => ({ ...it, data: {
          ...it.data, kind: it.data.kind ?? 0, want: list(it.data.want), choices: PARTS.map((_, k) => it.data.choices?.[k] || []), boss: !!it.data.boss,
          fitted: it.data.fitted || PARTS.map(() => NONE), by: it.data.by || PARTS.map(() => ''), stowaway: !!it.data.stowaway,
        } })) },
      };
    }) as [TeamState, TeamState],
    ...(s.parade ? { parade: { ...s.parade, candidates: list(s.parade.candidates), votes: s.parade.votes || {} } } : {}),
  };
}

export const zones = (c: ConveyorConfig): Zone[] => evenZones(PARTS.length, c.zone);
const teamOf = (s: ConveyorState, pid: PlayerId) => teamIndexOf(s.teams, pid);
const isRight = (toy: Toy) => !toy.stowaway && toy.want.every((v, k) => toy.fitted[k] === v);
const wrongOn = (toy: Pick<Toy, 'want' | 'fitted'>) => toy.fitted.filter((f, k) => f !== NONE && f !== toy.want[k]).length;

/** A belt's level at `at`: its team's own deliveries, plus the round's age. */
export function levelAt(s: ConveyorState, t: TeamState, at: number): number {
  const c = s.cfg;
  return Math.max(0, Math.min(c.maxLevel, Math.floor(t.delivered / c.perLevel) + Math.floor(Math.max(0, at - s.startedAt) / c.timeLevelMs)));
}
export const speedAt = (c: ConveyorConfig, level: number) => c.baseSpeed * (1 + c.speedStep * level);
/** When the round's age next pushes the belts up a level. */
const nextTimeLevel = (s: ConveyorState, at: number) => s.startedAt + (Math.floor(Math.max(0, at - s.startedAt) / s.cfg.timeLevelMs) + 1) * s.cfg.timeLevelMs;

/** Who works each station (engines/roles.ts: the members in turn, a small team doubles up). */
export const crewFor = (members: PlayerId[]): PlayerId[][] => jobCrews(members, PARTS.length);
/** May `who` work station `k`: it is theirs, or its whole crew has dropped out and they are on the team. */
const mayWork = (ctx: { connected: (p: PlayerId) => boolean }, t: TeamState, who: PlayerId, k: number): boolean =>
  jobOpen(ctx.connected, t.crew, t.members, who, k);

/** One team's belt brought up to `now`: toys enter, ride, and fall off the end onto the sleigh, down the creature
 *  chute or into the bin; the speed follows the level. Stops the moment the team reaches the quota (`wonAt`). */
function runTeam(s: ConveyorState, t0: TeamState, now: number): { team: TeamState; wonAt: number | null; events: string[] } {
  let t = t0, belt = t0.belt, level = 0;
  const events: string[] = [];
  // (a toy enters at the level its belt is at then: the level holds still through each step below)
  const make = (n: number) => {
    const o = s.orders[n % s.orders.length], { want, choices } = orderAt(s.cfg, o, level);
    return { id: `${t0.teamId}-${n}`, data: { n, kind: o.kind, want, choices, boss: !!o.boss, fitted: PARTS.map(() => NONE), by: PARTS.map(() => ''), stowaway: o.stowaway } };
  };
  for (let turns = 0; turns < 2000; turns++) {
    level = levelAt(s, t, belt.asOf);
    belt = atSpeed(belt, speedAt(s.cfg, level));
    const until = Math.min(now, nextTimeLevel(s, belt.asOf));
    const r = next(belt, until, s.cfg.gap, make);
    belt = r.belt;
    if (!r.event) { if (until >= now) break; continue; }             // the round's age moved the level: set the speed again
    if (r.event.kind !== 'off') continue;
    const toy = r.event.item.data;
    if (toy.stowaway) {
      const took = t.delivered > 0 ? 1 : 0;
      t = { ...t, delivered: t.delivered - took, stolen: t.stolen + 1 };
      events.push(took ? `🎁 A raccoon made off with one of team ${t.teamId}'s toys!` : `🎁 A raccoon rode team ${t.teamId}'s belt to the end and found nothing to take`);
    } else if (isRight(toy)) {
      const worth = toy.boss ? 2 : 1;
      const credit = { ...t.credit };
      for (const p of toy.by) if (p) credit[p] = (credit[p] || 0) + worth / PARTS.length;
      t = { ...t, delivered: t.delivered + worth, credit };
      if (s.stage === 'running' && t.delivered >= s.cfg.quota) return { team: { ...t, belt }, wonAt: r.event.at, events };
    } else if (toy.fitted.every((f) => f !== NONE)) {
      // every piece on, one or more wrong: a creature. Kept and named; it counts as a reject all the same
      const c: Creature = { id: r.event.item.id, teamId: t.teamId, kind: toy.kind, boss: toy.boss, want: toy.want, fitted: toy.fitted, by: toy.by, wrong: wrongOn(toy), name: creatureName(toy.kind, toy.fitted, toy.want), at: r.event.at };
      t = { ...t, rejected: t.rejected + 1, made: t.made + 1, creatures: [...t.creatures, c].slice(-KEEP_CREATURES) };
      events.push(`🎁 Team ${t.teamId} built a creature: ${c.name}!`);
    } else t = { ...t, rejected: t.rejected + 1 };
  }
  return { team: { ...t, belt }, wonAt: null, events };
}

/** The parade's line-up: the creatures with the most wrong pieces, then the newest, from both teams. */
export function paradeOf(teams: TeamState[]): string[] {
  return teams.flatMap((t) => t.creatures).sort((x, y) => y.wrong - x.wrong || y.at - x.at || (x.id < y.id ? -1 : 1)).slice(0, PARADE).map((c) => c.id);
}
const creatureById = (s: ConveyorState, id: string) => s.teams.flatMap((t) => t.creatures).find((c) => c.id === id);

/** The votes each candidate has. */
function tally(p: Parade): Record<string, number> {
  const out: Record<string, number> = Object.fromEntries(p.candidates.map((id) => [id, 0]));
  for (const id of Object.values(p.votes)) if (id in out) out[id] += 1;
  return out;
}
/** The room's funniest build: the most votes; level, more wrong pieces, then the earlier creature. None without a vote. */
export function funniest(s: ConveyorState): Creature | undefined {
  if (!s.parade) return undefined;
  const n = tally(s.parade);
  return s.parade.candidates.map((id) => creatureById(s, id)!).filter((c) => c && n[c.id] > 0)
    .sort((x, y) => n[y.id] - n[x.id] || y.wrong - x.wrong || x.at - y.at || (x.id < y.id ? -1 : 1))[0];
}

/** The belts stand still and empty (the game is decided). */
const stopped = (teams: TeamState[]) => teams.map((t): TeamState => ({ ...t, belt: { ...t.belt, speed: 0, items: [] } })) as [TeamState, TeamState];

/** The game is decided. With creatures made, the parade first (the winner is settled already and never changes); else the end. */
function finish(ctx: MatchCtx, s: ConveyorState, winner: 'A' | 'B' | null, reason: string, events: string[] = []): Transition<ConveyorState> {
  // (no `winner: null`: a stored state drops nulls, and the state must read the same before and after a save)
  const decided: ConveyorState = { ...s, ...(winner ? { winner } : {}), teams: stopped(s.teams) };
  const candidates = paradeOf(decided.teams);
  if (!candidates.length) return conclude(ctx, decided, reason, events);
  const parade: Parade = { endsAt: ctx.now + s.cfg.voteMs, candidates, votes: {}, reason };
  const state: ConveyorState = { ...decided, stage: 'parade', parade };
  const said = winner ? `Team ${winner} wins` : 'Level';
  return { state, deadlines: deadlines(state), events: [...events, `🎁 ${said}! First, the creature parade: vote for the funniest build`] };
}

/** The end: the result, as captainTeams makes it, and a Party point for each builder of the room's funniest creature. */
function conclude(ctx: MatchCtx, s: ConveyorState, reason: string, events: string[] = []): Transition<ConveyorState> {
  const top = funniest(s);
  const done: ConveyorState = { ...s, stage: 'done', teams: stopped(s.teams), ...(s.parade ? { parade: { ...s.parade, ...(top ? { top: top.id } : {}) } } : {}) };
  const [a, b] = s.teams;
  const builders = top ? [...new Set(top.by.filter(Boolean))] : [];
  const metrics: Record<string, unknown> = {
    delivered: { A: a.delivered, B: b.delivered }, rejected: { A: a.rejected, B: b.rejected }, stolen: { A: a.stolen, B: b.stolen }, creatures: { A: a.made, B: b.made },
    teams: s.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, members: t.members })), belt: BELT_VERSION,
    ...(s.parade ? { parade: { votes: tally(s.parade), ...(top ? { winner: { id: top.id, name: top.name, teamId: top.teamId, builders } } : {}) } } : {}),
    // (one line of the game's own for the shared ending: core/minigames/ceremony.ts)
    ...(top ? { line: `Funniest build: ${top.name}` } : {}),
  };
  const out = captainTeams({ gameId: conveyor.id, instanceId: ctx.instanceId, mode: ctx.mode, duelists: ctx.duelists!, policyVersion: '3', label: '🎁 Gift Conveyor' }, s.teams, s.winner ?? null, reason, s.cfg.rewardBase, metrics);
  const result: GameResult = builders.length ? { ...out.result, rewards: withPoint(out.result.rewards || [], builders) } : out.result;
  return { state: done, result, events: [...events, out.event, ...(top ? [`🎁 Funniest build: ${top.name}`] : [])] };
}
/** One more Party point for each of `ids`, merged with what they already get. */
function withPoint(rewards: NonNullable<GameResult['rewards']>, ids: PlayerId[]): NonNullable<GameResult['rewards']> {
  const out = rewards.map((r) => (ids.includes(r.playerId) ? { ...r, points: r.points + 1, reason: `${r.reason || 'the game'} and the funniest build` } : r));
  for (const id of ids) if (!rewards.some((r) => r.playerId === id)) out.push({ playerId: id, points: 1, reason: 'the funniest build' });
  return out;
}

/** What is due next by itself: a toy entering or leaving either belt, the level going up, the bell; in the parade, the vote's end. */
function deadlines(s: ConveyorState) {
  if (s.stage === 'parade' && s.parade) return [{ id: 'vote', at: s.parade.endsAt }];
  const soonest = Math.min(...s.teams.map((t) => nextAt(atSpeed(t.belt, speedAt(s.cfg, levelAt(s, t, t.belt.asOf))))), nextTimeLevel(s, Math.max(...s.teams.map((t) => t.belt.asOf))));
  return bellAndTick(s.endsAt, soonest);
}

/** Both belts brought up to `now` (never past the bell), and everything that follows from it: a team
 *  reaching the quota, the bell, overtime. `over`: the game is decided (the parade, or its result). */
function settle(ctx: MatchCtx, s: ConveyorState): { state: ConveyorState; over?: Transition<ConveyorState>; events: string[] } {
  const now = Math.min(ctx.now, s.endsAt);
  const ran = s.teams.map((t) => runTeam(s, t, now));
  const events = ran.flatMap((r) => r.events);
  const state: ConveyorState = { ...s, teams: ran.map((r) => r.team) as [TeamState, TeamState] };
  const [a, b] = ran;
  if (a.wonAt != null && a.wonAt === b.wonAt) {
    // a dead heat (both sleighs full in the same instant): fewer rejects wins; level on those too, they play on in
    // overtime, where the first team ahead wins
    const [ha, hb] = state.teams;
    if (ha.rejected !== hb.rejected) return { state, events, over: finish(ctx, state, ha.rejected < hb.rejected ? 'A' : 'B', 'a dead heat: fewer rejects', events) };
    const extra: ConveyorState = { ...state, stage: 'overtime', endsAt: a.wonAt + s.cfg.overtimeMs };
    return { state: extra, events: [...events, '🎁 A dead heat! Overtime: the first team ahead wins'] };
  }
  if (a.wonAt != null || b.wonAt != null) {
    const first = b.wonAt == null || (a.wonAt != null && a.wonAt <= b.wonAt) ? 'A' : 'B';
    return { state, events, over: finish(ctx, state, first, `first to ${s.cfg.quota} toys`, events) };
  }
  const [ta, tb] = state.teams;
  // overtime is sudden: the moment one team is ahead, it has won
  if (s.stage === 'overtime' && ta.delivered !== tb.delivered) return { state, events, over: finish(ctx, state, ta.delivered > tb.delivered ? 'A' : 'B', 'ahead in overtime', events) };
  if (ctx.now < s.endsAt) return { state, events };
  // the bell: more toys wins; level → overtime once; then fewer rejects; then the host
  if (ta.delivered !== tb.delivered) return { state, events, over: finish(ctx, state, ta.delivered > tb.delivered ? 'A' : 'B', 'more toys on the sleigh at the bell', events) };
  if (s.stage === 'running') {
    const extra: ConveyorState = { ...state, stage: 'overtime', endsAt: ctx.now + s.cfg.overtimeMs };
    return { state: extra, events: [...events, '🎁 Level! Overtime: the first team ahead wins'] };
  }
  if (ta.rejected !== tb.rejected) return { state, events, over: finish(ctx, state, ta.rejected < tb.rejected ? 'A' : 'B', 'level after overtime: fewer rejects', events) };
  return { state, events, over: finish(ctx, state, null, 'level after overtime, with as many rejects', events) };
}

/** The game as it stands right now: the stored state, or (while the belts run) the belts brought up to now. `over`:
 *  it was decided just now (its transition: into the parade, or the end). */
function current(ctx: MatchCtx, s0: ConveyorState): { s: ConveyorState; over?: Transition<ConveyorState>; events: string[] } {
  if (s0.stage === 'parade' || s0.stage === 'done') return { s: s0, events: [] };
  const now = settle(ctx, s0);
  return now.over ? { s: now.over.state, over: now.over, events: now.over.events || [] } : { s: now.state, events: now.events };
}

/** A vote in the parade; once everyone playing who is still here has voted, the end. */
function vote(ctx: MatchCtx, s: ConveyorState, who: PlayerId, creature: string, events: string[]): Transition<ConveyorState> {
  const p = s.parade!;
  const state: ConveyorState = { ...s, parade: { ...p, votes: { ...p.votes, [who]: creature } } };
  const all = ctx.participants.filter((id) => ctx.connected(id)).every((id) => state.parade!.votes[id] != null);
  if (all) return conclude(ctx, state, p.reason, events);
  return { state, deadlines: deadlines(state), ...(events.length ? { events } : {}) };
}

export const conveyor: GameDefinition<ConveyorConfig, ConveyorState, ConveyorAction> = {
  id: 'gift_conveyor', version: '3', label: 'The Great Gift Conveyor', emoji: '🎁',
  rules: 'The duellists captain two teams, each with a conveyor on the shared screen. Toys come in kinds: bear, robot, train and car. As a toy rolls past your station, fit the piece it asks for before it has gone by (the faster your belt, the stranger the orders). Finished toys go on the sleigh; first team to fill it wins. A boss order counts double. A wrong piece makes a creature: at the end the room votes for the funniest, and its builders get a Party point. Shoo off any raccoon!',
  categories: ['team_based', 'cross_device', 'real_time_action'],
  supportedModes: ['captain_teams'],
  maxPlayers: 8,
  bestOf: 3,
  compatibility: {
    version: 1, environments: ['in_person', 'remote', 'hybrid'], displayRole: 'required_shared_world', topology: ['phone_to_shared_display'],
    devices: [{ feature: 'touch', required: false, fallback: 'buttons work with a mouse or keyboard' }], players: { min: 2, max: 40 }, modes: ['captain_teams'],
  },

  validateConfig(raw) {
    const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<ConveyorConfig>;
    const c: ConveyorConfig = { ...DEFAULTS, ...r };
    const chance = (x: number) => typeof x === 'number' && x >= 0 && x <= 1;
    const ok = c.quota >= 1 && c.roundMs > 0 && c.overtimeMs > 0 && c.baseSpeed > 0 && c.baseSpeed <= 1 && c.speedStep >= 0 && c.maxLevel >= 0 && c.perLevel >= 1
      && c.timeLevelMs > 0 && c.gap > 0.05 && c.zone > 0 && c.zone < 1 / (PARTS.length + 1) && c.zone < c.gap && chance(c.stowawayChance)
      && Number.isInteger(c.bossEvery) && c.bossEvery >= 0 && typeof c.voteMs === 'number' && c.voteMs >= 1000 && chance(c.slipChance) && chance(c.slipSpread)
      && chance(c.mixStep) && chance(c.mixCap);
    if (!ok) throw new Error('bad Gift Conveyor settings');
    return c;
  },

  // overtime, then fewer rejects, settle nearly every tie; a dead level goes to the host
  canAlwaysResolve: (mode) => (mode === 'captain_teams' ? { ok: true } : { ok: false, reason: 'captains and teams only' }),

  createInitialState(ctx, c) {
    if (!ctx.duelists) throw new Error('the Gift Conveyor needs two captains');
    const deal = dealTeams(ctx, c.teams);
    const orders = makeOrders(ctx.rng, Math.max(24, c.quota * 4), c.stowawayChance, c.bossEvery);
    const state: ConveyorState = {
      cfg: c, stage: 'running', startedAt: ctx.now, endsAt: ctx.now + c.roundMs, orders,
      teams: deal.teams.map((t): TeamState => ({
        teamId: t.teamId, captainId: t.captainId, members: t.memberIds, crew: crewFor(t.memberIds),
        belt: newBelt<Toy>(ctx.now, speedAt(c, 0)), delivered: 0, rejected: 0, stolen: 0, made: 0, creatures: [], credit: {},
      })) as [TeamState, TeamState],
    };
    return { state, deadlines: deadlines(state), events: [`🎁 Team ${deal.teams[0].teamId} vs team ${deal.teams[1].teamId}: go!`] };
  },

  // the parade's vote is open to everyone at the table, playing or not (runtime.ts asks this of a non-participant)
  openTo(raw, action) {
    const s = raw as ConveyorState | undefined;
    return s?.stage === 'parade' && (action === undefined || (action as { kind?: unknown } | null)?.kind === 'vote');
  },

  validateAction(ctx, raw, who, a0) {
    const s0 = whole(raw);
    const a = a0 as { kind?: unknown; toy?: unknown; variant?: unknown; creature?: unknown } | null;
    if (s0.stage === 'done') return { ok: false, error: 'The sleigh has left' };
    // as the game stands right now
    const { s, over } = current(ctx, s0);
    if (a?.kind === 'vote') {
      if (s.stage !== 'parade' || !s.parade) return { ok: false, error: 'Nothing to vote on yet' };
      if (typeof a.creature !== 'string' || !s.parade.candidates.includes(a.creature)) return { ok: false, error: 'Pick one of the creatures' };
      return { ok: true, action: { kind: 'vote', creature: a.creature } };
    }
    if (over || s.stage === 'parade') return { ok: false, error: 'The sleigh has left' };
    const ti = teamOf(s, who);
    if (ti < 0) return { ok: false, error: "You're not on a team" };
    const t = s.teams[ti];
    const it = typeof a?.toy === 'string' ? t.belt.items.find((x) => x.id === a.toy) : undefined;
    if (!it) return { ok: false, error: 'That one has gone by' };
    const k = zoneOf(zones(s0.cfg), it.pos);
    if (k < 0) return { ok: false, error: 'It is between stations' };
    if (!mayWork(ctx, t, who, k)) return { ok: false, error: 'That is not your station' };
    if (a?.kind === 'shoo') return it.data.stowaway ? { ok: true, action: { kind: 'shoo', toy: it.id } } : { ok: false, error: 'Nothing to shoo' };
    if (a?.kind !== 'fit') return { ok: false, error: 'Fit a piece, or shoo' };
    if (it.data.stowaway) return { ok: false, error: 'That is a raccoon: shoo it off!' };
    if (!Number.isInteger(a.variant) || !it.data.choices[k].includes(a.variant as number)) return { ok: false, error: 'Pick one of the pieces' };
    if (it.data.fitted[k] !== NONE) return { ok: false, error: 'That piece is already on' };
    return { ok: true, action: { kind: 'fit', toy: it.id, variant: a.variant as number } };
  },

  reduce(ctx, raw, who, a) {
    const s0 = whole(raw);
    const { s, over, events } = current(ctx, s0);
    if (a.kind === 'vote') return s.stage === 'parade' ? vote(ctx, s, who, a.creature, events) : over ?? { state: s, deadlines: deadlines(s) };
    if (over) return over;
    const ti = teamOf(s, who);
    let t = s.teams[ti];
    const it = t.belt.items.find((x) => x.id === a.toy);
    if (!it) return { state: s, deadlines: deadlines(s), events };
    const k = zoneOf(zones(s.cfg), it.pos);
    let items: BeltItem<Toy>[];
    if (a.kind === 'shoo') {
      items = t.belt.items.filter((x) => x !== it);
      t = { ...t, credit: { ...t.credit, [who]: (t.credit[who] || 0) + 0.25 } };
    } else {
      const fitted = it.data.fitted.map((v, i) => (i === k ? a.variant : v)), by = it.data.by.map((p, i) => (i === k ? who : p));
      items = t.belt.items.map((x) => (x === it ? { ...x, data: { ...x.data, fitted, by } } : x));
    }
    t = { ...t, belt: { ...t.belt, items } };
    const state: ConveyorState = { ...s, teams: s.teams.map((x, i) => (i === ti ? t : x)) as [TeamState, TeamState] };
    return { state, deadlines: deadlines(state), ...(events.length ? { events } : {}) };
  },

  onDeadline(ctx, raw, id) {
    const s0 = whole(raw);
    if (s0.stage === 'done') return { state: s0 };
    if (s0.stage === 'parade' && s0.parade) return ctx.now >= s0.parade.endsAt ? conclude(ctx, s0, s0.parade.reason) : { state: s0, deadlines: deadlines(s0) };
    // the bell is its deadline coming due (the room's clock is the judge of that, not this state's note of it)
    const s = ringBell(s0, id, ctx.now);
    const now = settle(ctx, s);
    if (now.over) return now.over;
    return { state: now.state, deadlines: deadlines(now.state), ...(now.events.length ? { events: now.events } : {}) };
  },

  shiftTime(raw, ms) {
    const s = whole(raw);
    return {
      ...s, startedAt: s.startedAt + ms, endsAt: s.endsAt + ms,
      teams: s.teams.map((t): TeamState => ({ ...t, belt: { ...t.belt, asOf: t.belt.asOf + ms }, creatures: t.creatures.map((c) => ({ ...c, at: c.at + ms })) })) as [TeamState, TeamState],
      ...(s.parade ? { parade: { ...s.parade, endsAt: s.parade.endsAt + ms } } : {}),
    };
  },

  offers(ctx, raw, who) {
    const s0 = whole(raw);
    if (s0.stage === 'done') return [];
    // the parade: a simulated hand votes once, for any of them (anyone at the table may: openTo)
    if (s0.stage === 'parade') return s0.parade && s0.parade.votes[who] == null ? s0.parade.candidates.map((creature) => ({ kind: 'vote' as const, creature })) : [];
    const ti = teamOf(s0, who);
    if (ti < 0) return [];
    const now = settle(ctx, s0);
    if (now.over) return [];
    const t = now.state.teams[ti], zs = zones(s0.cfg), c = s0.cfg;
    // a simulated hand fits a piece on whatever is at one of its stations: the right one, or (now and then, more often
    // the less skilled it is) one of the wrong ones on offer
    for (const it of t.belt.items) {
      const k = zoneOf(zs, it.pos);
      if (k < 0 || !mayWork(ctx, t, who, k)) continue;
      if (it.data.stowaway) return [{ kind: 'shoo', toy: it.id }];
      if (it.data.fitted[k] !== NONE) continue;
      const right = it.data.want[k], wrong = it.data.choices[k].filter((x) => x !== right);
      const slip = ctx.skill != null && wrong.length > 0 && ctx.rng() < c.slipChance + c.slipSpread * (1 - ctx.skill) ** 2;
      return [{ kind: 'fit', toy: it.id, variant: slip ? wrong[int(ctx.rng, wrong.length)] : right }];
    }
    return [];
  },

  projectForPlayer(raw, pid, now) {
    const s = whole(raw);
    const ti = teamOf(s, pid);
    const mine = ti >= 0 ? PARTS.map((_, k) => k).filter((k) => s.teams[ti].crew[k].includes(pid)) : [];
    const v = publicView(s, now);
    const myVote = s.parade?.votes[pid];
    return { ...v, myTeam: myTeamOf(s.teams, pid), myStations: mine, ...(v.parade && myVote != null ? { parade: { ...v.parade, myVote } } : {}) };
  },
  projectForTv: (raw, now) => publicView(whole(raw), now),
  projectForHost: (raw, now) => publicView(whole(raw), now),
};

const creatureView = (c: Creature): ConveyorCreatureView => ({ id: c.id, teamId: c.teamId, kind: c.kind, boss: c.boss, want: c.want, fitted: c.fitted, by: c.by, wrong: c.wrong, name: c.name });

/** Both belts as every screen draws them: where each toy was at `asOf` and how fast the belt runs (a
 *  screen works out where it is now), what each toy is and wants and has, who works which station; the
 *  creatures; in the parade its line-up, the votes so far and when it closes. */
function publicView(s: ConveyorState, now: number): ConveyorView {
  const p = s.parade;
  return {
    stage: s.stage, endsAt: s.endsAt, quota: s.cfg.quota, winner: s.winner ?? null, kinds: KINDS, parts: PARTS, variants: VARIANTS, zones: zones(s.cfg),
    teams: s.teams.map((t) => {
      const level = levelAt(s, t, Math.min(now, s.endsAt));
      return {
        teamId: t.teamId, captainId: t.captainId, members: t.members, crew: t.crew, delivered: t.delivered, rejected: t.rejected, stolen: t.stolen,
        level, speed: s.stage === 'running' || s.stage === 'overtime' ? t.belt.speed : 0, asOf: t.belt.asOf, made: t.made,
        toys: t.belt.items.map((it) => ({ id: it.id, pos: it.pos, kind: it.data.kind, boss: it.data.boss, want: it.data.want, choices: it.data.choices, fitted: it.data.fitted, stowaway: it.data.stowaway })),
        creatures: t.creatures.map(creatureView),
      };
    }),
    ...(p ? { parade: {
      endsAt: p.endsAt, candidates: p.candidates.map((id) => creatureById(s, id)).filter((c): c is Creature => !!c).map(creatureView),
      votes: tally(p), voters: Object.keys(p.votes).length, ...(p.top ? { top: p.top } : {}),
    } } : {}),
  };
}
