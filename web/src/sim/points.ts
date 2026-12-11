// The points model: whole nights on the real engine, with everything that pays a Party point left on. The chip
// model (simulate.ts, `npm run analyze:economics`) settles every duel by a coin and plays no phone game; this one
// rides the same driver through its `night` hooks, so on top of it:
//   - the real wheel picks each duel's game (`spinDuelGame` over `duelOptions`: the room duels and the night's games),
//   - the table calls each duel through the real `voteOnDuel`, and `resolveDuel` pays the right calls,
//   - a phone game is set up by the real `startDuelApp` (roster, teams, the bot on a short team, the series), ended
//     with a result from a pool of real simulated games (points-pool.ts) or played press by press (`real`), and
//     then the room's own `arenaOver` runs the series, the rewards and the hand-off,
//   - a tied bid goes through the real `tieGames`.
// No reward rule is written here: every point is one the engine paid, read back by comparing each player's
// `partyPoints`, `callPoints` and `duelsFought` before and after every change and noting what was on at the time.
// Points never change what anyone does in this model (strategies read chips and gifts), so a what-if on the points
// (other call rates, a source taken away, a medal table for a game that is not on the wheel) is worked out on the same
// nights, not on new ones: the comparison is exactly paired. So is a what-if on the reward rules themselves
// (points-rules.ts): a night keeps every payout line, every call's draws and every duel's two, and they are priced
// again under other rules.
import * as A from '../core/actions';
import { DEFAULT_DUEL_GAMES, duelAppWinner, duelGameStep } from '../core/duelgame';
import { hostAuto } from '../core/hostauto';
import type { GameResult as ArenaResult } from '../core/minigames/contracts';
import { assignTeams } from '../core/minigames/engines/teams';
import { arenaOf, arenaStop } from '../core/minigames/runtime';
import type { ArenaInstance } from '../core/minigames/runtime';
import { GAMES } from '../core/party';
import type { PartyGame } from '../core/party';
import { rng as makeRng, shuffle } from '../core/rng';
import type { Rng } from '../core/rng';
import { atTable, fairRoster } from '../core/roster';
import { callPoints, callWorth, partyMvps, partyScore, partyStandings } from '../core/scoring';
import { config } from '../core/settings';
import { Tx } from '../core/tx';
import type { Game, Plan, PlayerId, Settings } from '../core/types';
import { closeVoting, voteStatus } from '../core/voting';
import { PEOPLE, playArena, TABLES } from './arena-sim';
import type { Person } from './arena-sim';
import { Pool, teamsOf } from './points-pool';
import { exact, priced } from './points-rules';
import type { Rules } from './points-rules';
import { answer, steps } from './simulate';
import type { GameResult, NightHooks, NightTable } from './simulate';
import { aggressive, passive, valueScaled } from './strategies';
import type { Strategy } from './strategies';

// ---- the what-if seam ----------------------------------------------------------------------------------

/** What a what-if game's ending must say: which duelist takes the duel, the podium (best first, up to three of the
 *  entrants), and the members of the winning team who are at the table (none when no team won). */
export interface WhatIfOutcome {
  winnerDuelist: PlayerId; podium: PlayerId[]; teamMembers: PlayerId[];
  /** A bot filling in on the short team, as the podium names it: it keeps a place it takes and is paid nothing. */
  bot?: PlayerId;
  /** The game could not say which team won and the host decided (a coin). */
  hostDecided?: boolean;
}
/** How a what-if game ends. `participants`: everyone in it, the two duelists first. `teams`: two teams of them, each
 *  listed captain first (the captains are the duelists, in the same order). `rng`: its own dice, so plugging another
 *  generator in moves nothing else in the night. */
export type OutcomeGenerator = (participants: PlayerId[], teams: [PlayerId[], PlayerId[]], rng: Rng) => WhatIfOutcome;
/** A game that is not on the wheel, put there beside the others to see what its points would do. */
export interface WhatIfGame {
  /** Its name on the wheel. */
  name: string;
  generate: OutcomeGenerator;
  /** The most people it holds (absent: the whole table rides). A bigger table sends the real roster rule's pick. */
  maxPlayers?: number;
}
/** One way of paying a what-if game: Party points down the podium, and to each member of the winning team. */
export interface MedalOption { label: string; ladder: number[]; team: number }
const LADDERS: [string, number[]][] = [['3 / 2 / 1', [3, 2, 1]], ['5 / 3 / 1', [5, 3, 1]], ['2 / 1 / 0', [2, 1, 0]], ['gold only (3)', [3, 0, 0]]];
/** The medal tables compared: each ladder with and without a point for every member of the winning team. */
export const MEDAL_OPTIONS: MedalOption[] = LADDERS.flatMap(([label, ladder]) => [{ label, ladder, team: 0 }, { label: `${label} + team 1`, ladder, team: 1 }]);

/** A game with nothing behind it, for checking the seam: a random knockout. The podium is three of the entrants
 *  drawn evenly, and the team of the one who came first wins (its captain takes the duel). The report's snowboard
 *  event is the real one (`snowboardEvent`, points-pool.ts). */
export const randomKnockout: OutcomeGenerator = (participants, teams, rng) => {
  const podium = shuffle(participants, rng).slice(0, 3);
  const team = teams[0].includes(podium[0]) ? teams[0] : teams[1];
  return { winnerDuelist: team[0], podium, teamMembers: [...team] };
};
export const RANDOM_KNOCKOUT: WhatIfGame = { name: 'Random knockout (what-if)', generate: randomKnockout };

/** One time the what-if game came up. */
export interface WhatIfEvent extends WhatIfOutcome { duel: number; participants: PlayerId[]; teams: [PlayerId[], PlayerId[]] }
/** What one event pays under a medal table (a bot is paid nothing, and its medal goes to nobody). */
export function medalPoints(e: WhatIfOutcome, option: MedalOption): Record<PlayerId, number> {
  const out: Record<PlayerId, number> = {};
  e.podium.forEach((id, i) => { if (id !== e.bot && (option.ladder[i] || 0) > 0) out[id] = (out[id] || 0) + option.ladder[i]; });
  if (option.team > 0) for (const id of e.teamMembers) if (id !== e.bot) out[id] = (out[id] || 0) + option.team;
  return out;
}

// ---- a night -------------------------------------------------------------------------------------------

export interface NightOptions {
  players: number;
  seed: number;
  /** One per seat (absent: `mixedTable`). */
  strategies?: Strategy[];
  /** The house settings, over the night's defaults (the default game list, the wheel, calls open). */
  settings?: Settings;
  /** The chance an eligible player calls a duel, and the chance a call is right. */
  callRate?: number;
  accuracy?: number;
  /** Where phone games' endings come from (one pool can serve every night of a run). */
  pool?: Pool;
  /** Play every phone game press by press in the night's own room instead of drawing its ending from the pool. */
  real?: boolean;
  /** Who plays a `real` game (the pool has its own). */
  people?: keyof typeof TABLES | Person[];
  /** A game that is not on the wheel, added to it. */
  whatIf?: WhatIfGame;
  /** Pay the what-if game into the night's points with this medal table (absent: it pays nothing, and `withMedals`
   *  lays any table over the night afterwards). */
  pay?: MedalOption;
}
export const CALL_RATE = 0.85, ACCURACY = 0.6;

/** Where a point came from. */
export type Source = 'duel' | 'call' | `game:${string}`;
/** How a game's points are earned: by its winning team, by place, by lasting; `medal`: a what-if game's table. */
export type Kind = 'team' | 'place' | 'survive' | 'medal';

export interface DuelRecord {
  index: number;
  /** sealed, gambit, reprisal, yield, steal, auction, nobids. */
  kind: string;
  /** What settled it: 'room' (a duel played in the room), a phone game's id, or 'whatif'. */
  game: string;
  duelists: [PlayerId, PlayerId];
  winner: PlayerId;
  /** How the winner was found: the game named them; a room duel (a coin here); the host, when a game could not say. */
  by: 'game' | 'room' | 'host';
  /** Rounds played (a series at a big table: up to three). */
  rounds: number;
  /** Everyone who could call it, with their two draws: they call when `u1` is under the call rate, and are right when
   *  `u2` is under the accuracy. Kept so any rate and accuracy can be worked out on the same night. */
  callers: { id: PlayerId; u1: number; u2: number }[];
  /** Game points this duel's game paid, by player (not the point for fighting, not the calls). */
  paid: Record<PlayerId, number>;
  /** Everyone at the table who played in its game, in any round of it (none for a duel played in the room). */
  players: PlayerId[];
}
/** One payment of game points, as the engine made it. */
export interface PayLine {
  /** It was a duel's game or a tied bid's, and which: the duel's index, or the tie's place in `ties`. */
  use: 'duel' | 'tie';
  at: number;
  game: string;
  kind: Kind;
  /** The round of a series it was paid for (1 when there is no series). */
  round: number;
  id: PlayerId;
  points: number;
  /** The player was one of the two the game was between: the duelists, or a tied pair playing head to head. */
  duelist: boolean;
}
/** One Whack-an-Elf or Sketch-Off, as it ended: everyone best first, and each one's score. */
export interface PartyRecord {
  use: 'duel' | 'tie';
  at: number;
  type: string;
  ranking: PlayerId[];
  scoreOf: Record<PlayerId, number>;
  /** The house's prize setting when it was played ('none': it paid nothing). */
  prize: string;
}
export interface TieRecord {
  /** The duel it led to. */
  duel: number;
  tied: number;
  goal: 'pick_one' | 'pick_two';
  /** The game picked for it. */
  game: string;
  /** It could not decide and Whack-an-Elf was played after it. */
  fallback: boolean;
  /** Points paid by its game or games, by player. */
  paid: Record<PlayerId, number>;
}
export interface ArenaRecord {
  duel: number;
  use: 'duel' | 'tie';
  /** For a tied bid's game: the tie's place in `ties`. */
  tie?: number;
  gameId: string;
  /** How its points are earned. */
  kind: Kind;
  /** The two it is between, when it has two. */
  duelists: [PlayerId, PlayerId] | null;
  /** Each player's score, where the game's result gives one. */
  scores: Record<PlayerId, number>;
  /** The room paid its rewards (false: a tie it could not decide, played again as Whack-an-Elf). */
  settled: boolean;
  mode: string;
  round: number;
  participants: PlayerId[];
  /** A bot filling in on a short team, and what the game's result recommended for it (it is never paid). */
  bot: PlayerId | null;
  botRecommended: number;
  status: string;
  /** The rewards in the result the room was handed. */
  rewards: Record<PlayerId, number>;
  /** Points paid beyond what its ladder gives one player a place (level scores each take the full value). */
  levelExtra: number;
}
export interface Night {
  seed: number;
  ids: PlayerId[];
  /** Each player's Party Score as the engine left it. */
  final: Record<PlayerId, { partyPoints: number; votingWins: number; callPoints: number; duelsFought: number; score: number }>;
  /** Each player's points by where they came from, read off the engine step by step. */
  by: Record<PlayerId, Partial<Record<Source, number>>>;
  /** How each game's points are earned. */
  kinds: Record<string, Kind>;
  duels: DuelRecord[];
  ties: TieRecord[];
  arenas: ArenaRecord[];
  /** Every Whack-an-Elf and Sketch-Off, and every payment of game points, in the order they happened. */
  parties: PartyRecord[];
  lines: PayLine[];
  whatIfs: WhatIfEvent[];
  callRate: number;
  accuracy: number;
  /** The chip model's own tally of the same night. */
  chips: GameResult;
}

/** A table of people who bid differently, turned by the seed so no seat keeps a habit: most bid what a gift is worth
 *  to them, some bid low or high whatever it is, one never bids. A table that all bid alike ties on every gift. */
export function mixedTable(players: number, seed: number): Strategy[] {
  const mix = [valueScaled, aggressive(2), valueScaled, aggressive(1), aggressive(3), passive, valueScaled, aggressive(4)];
  return Array.from({ length: players }, (_, i) => mix[(i + seed) % mix.length]);
}

/** The night's house settings: the default game list on the wheel, calls open, and no briefing or practice (the
 *  model has nobody to press Ready, and a practice round pays nothing). */
export const NIGHT_SETTINGS: Settings = { duelPick: 'wheel', readyCheck: false, practiceRound: false, autoDraw: false };

const mixSeed = (seed: number, salt: number) => ((Math.imul(seed ^ salt, 2654435761) >>> 0) || 1);
const num = (g: Game, id: PlayerId, k: 'partyPoints' | 'votingWins' | 'duelsFought') => g.players?.[id]?.[k] || 0;

let shared: Pool | null = null;
/** The pool nights use when they are not handed one. */
export const sharedPool = (): Pool => (shared ??= new Pool());

/** One whole night. */
export function playNight(o: NightOptions): Night {
  const strategies = o.strategies ?? mixedTable(o.players, o.seed);
  const callRate = o.callRate ?? CALL_RATE, accuracy = o.accuracy ?? ACCURACY;
  const pool = o.pool ?? sharedPool();
  // three streams of their own: the night's (wheel, coins, which pooled ending), the callers', the what-if game's
  const dice = makeRng(mixSeed(o.seed, 0x6e696768)), callDice = makeRng(mixSeed(o.seed, 0x63616c6c)), whatIfDice = makeRng(mixSeed(o.seed, 0x77686966));
  const ids = Array.from({ length: o.players }, (_, i) => `p${i}`);
  const night: Night = {
    seed: o.seed, ids, final: {}, by: Object.fromEntries(ids.map((id) => [id, {}])), kinds: {}, duels: [], ties: [], arenas: [], parties: [], lines: [], whatIfs: [],
    callRate, accuracy, chips: null as unknown as GameResult,
  };
  let inDuel = false;            // between a duel's start and its resolution: a game's points are that duel's
  let paying: string | null = null;
  const duelIx = () => (inDuel ? night.duels.length - 1 : night.duels.length);
  const credit = (id: PlayerId, source: Source, points: number) => { night.by[id][source] = (night.by[id][source] || 0) + points; };
  const tieIx = () => night.ties.length - 1;
  const played = (who: PlayerId[]) => { const d = night.duels[duelIx()]; if (d) for (const id of who) if (ids.includes(id) && !d.players.includes(id)) d.players.push(id); };

  /** Whatever was on when a Party point was paid. */
  const gameOn = (before: Game): { game: string; kind: Kind; use: 'duel' | 'tie' } => {
    if (paying) return { game: paying, kind: 'medal', use: 'duel' };
    const mg = before.minigame as PartyGame | undefined;
    if (mg && mg.type in GAMES) return { game: mg.type, kind: 'place', use: mg.minigameGoal === 'duel' ? 'duel' : 'tie' };
    const a = arenaOf(before);
    if (a) return { game: a.gameId, kind: a.mode === 'captain_teams' ? 'team' : a.result?.placements ? 'place' : 'survive', use: before.currentTurn?.tieArena ? 'tie' : 'duel' };
    throw new Error('points: a Party point was paid with no game on');
  };

  const run = (table: NightTable, plan: Plan) => table.run(plan);
  const auto = (table: NightTable, key: (k: string) => boolean): boolean => {
    const g = table.game();
    const step = hostAuto(g).find((s) => key(s.key));
    if (!step) return false;
    run(table, step.run(g, { now: table.now, rng: dice }));
    return true;
  };

  /** The people of a game played press by press: the duelists (or captains) alike, the rest as the table comes. */
  const peopleFor = (a: ArenaInstance): { people: Record<PlayerId, Person>; teamOf: (id: PlayerId) => 0 | 1 | null } => {
    const given = o.people ?? 'family';
    const list: Person[] = typeof given === 'string' ? TABLES[given].map((n) => PEOPLE[n]) : given;
    const teams = teamsOf(a);
    const teamOf = (id: PlayerId): 0 | 1 | null => (teams ? (teams[0].includes(id) ? 0 : 1) : null);
    const rest = shuffle(a.participants.filter((id) => !a.duelists?.includes(id)), dice);
    const people = Object.fromEntries(a.participants.map((id) => {
      const place = teams ? teams[teamOf(id)!].indexOf(id) : a.duelists?.includes(id) ? 0 : rest.indexOf(id) + 1;
      return [id, list[place % list.length]];
    }));
    return { people, teamOf };
  };

  /** The game in the arena, ended: by a pooled result put in its place, or played out. Then the room's own step. */
  const arenaPhase = (table: NightTable, use: 'duel' | 'tie'): number => {
    let rounds = 0;
    for (let guard = 0; guard < 8; guard++) {
      let g = table.game();
      const a = arenaOf(g);
      if (g.currentTurn?.phase !== 'minigame_arena' || !a) break;
      rounds += 1;
      const bot = a.fill?.bot?.id ?? null;
      let botRecommended = 0;
      if (o.real) {
        const { people, teamOf } = peopleFor(a);
        g = playArena(g, { ids: a.participants, people, teamOf, rng: makeRng(mixSeed(o.seed, Math.floor(dice() * 2 ** 31))), who: makeRng(mixSeed(o.seed, Math.floor(dice() * 2 ** 31))) }).game;
        // (a game nobody could finish: the host calls it off, as their button does)
        table.put(g);
        if (!arenaOf(g)!.result) run(table, arenaStop(g, 'no_contest', table.now));
      } else {
        const drawn = pool.draw(a, dice);
        botRecommended = (drawn.rewards || []).filter((r) => r.playerId === bot).reduce((s, r) => s + r.points, 0);
        // as the runtime takes a result in (`commit`): a bot filling in is not at the table and is recommended nothing
        const result: ArenaResult = bot && drawn.rewards ? { ...drawn, rewards: drawn.rewards.filter((r) => r.playerId !== bot) } : drawn;
        table.put({ ...g, arena: { ...a, result, lifecycle: 'completed', endedAt: table.now, deadlines: [], stateVersion: a.stateVersion + 1 } as ArenaInstance });
      }
      const done = arenaOf(table.game())!, res = done.result!;
      const rewards: Record<PlayerId, number> = {};
      for (const r of res.rewards || []) rewards[r.playerId] = (rewards[r.playerId] || 0) + r.points;
      const scores: Record<PlayerId, number> = {};
      for (const p of res.performance || []) if (p.score != null) scores[p.playerId] = p.score;
      const rec: ArenaRecord = {
        duel: duelIx(), use, ...(use === 'tie' ? { tie: tieIx() } : {}), gameId: a.gameId, kind: a.mode === 'captain_teams' ? 'team' : res.placements ? 'place' : 'survive',
        duelists: a.duelists ? [a.duelists[0], a.duelists[1]] : null, scores, settled: true,
        mode: a.mode, round: g.currentTurn?.duelSeries?.round ?? 1, participants: [...a.participants], bot, botRecommended,
        status: res.status, rewards, levelExtra: levelExtra(done, res),
      };
      night.arenas.push(rec);
      if (use === 'duel') played(a.participants);
      // the ending has been on the screens: the room hands the duel back, or deals the next round of a series
      if (!auto(table, (k) => k === `arena|${a.instanceId}|handoff`)) throw new Error('points: the room has no step for a finished game');
      // (a tie the game could not decide goes to Whack-an-Elf, and the game's own rewards are not paid)
      if (use === 'tie' && table.game().currentTurn?.phase === 'minigame_party') rec.settled = false;
    }
    return rounds;
  };

  const hooks: NightHooks = {
    rng: dice,
    settings: { ...NIGHT_SETTINGS, ...(o.whatIf ? { duelGames: [...DEFAULT_DUEL_GAMES, o.whatIf.name].join('\n') } : {}) },

    duel(table, kind) {
      const t0 = table.game().currentTurn!;
      const duelists: [PlayerId, PlayerId] = [t0.challengerId!, t0.defenderId!];
      const rec: DuelRecord = { index: night.duels.length, kind, game: 'room', duelists, winner: '', by: 'room', rounds: 0, callers: [], paid: {}, players: [] };
      night.duels.push(rec);
      inDuel = true;
      const coin = () => duelists[dice() < 0.5 ? 0 : 1];
      // the wheel picks the game, and the table may call the duel once it knows what it is
      if (duelGameStep(table.game())) auto(table, (k) => k.startsWith('spin|'));
      if (config(table.game().settings).voteWindow > 0) auto(table, (k) => k.startsWith('vote|'));
      const open = table.game();                       // the moment the calls are made in
      const eligible = voteStatus(open, table.now).eligible;
      const choice = open.currentTurn!.duelGame;

      let winner: PlayerId;
      if (choice?.kind === 'app' && choice.app) {
        rec.game = choice.app;
        // The game is played first only so that the model knows who was right: the calls below are made by the real
        // `voteOnDuel` on the table as it stood before the game (`open`), and nothing in the game reads them.
        if (voteStatus(table.game(), table.now).blocking) run(table, closeVoting(table.game()));
        if (!auto(table, (k) => k.startsWith('appgo|'))) throw new Error(`points: ${choice.app} did not start`);
        const phase = table.game().currentTurn?.phase;
        if (phase === 'minigame_party') { table.party(); rec.rounds = 1; }
        else if (phase === 'minigame_arena') rec.rounds = arenaPhase(table, 'duel');
        const named = duelAppWinner(table.game().currentTurn);
        if (named) { winner = named; rec.by = 'game'; } else { winner = coin(); rec.by = 'host'; }   // no contest: the host decides
      } else if (o.whatIf && choice?.name === o.whatIf.name) {
        rec.game = 'whatif'; rec.rounds = 1;
        const g = table.game();
        const entrants = fairRoster(g, duelists, o.whatIf.maxPlayers) ?? atTable(g, duelists);
        const participants = [...duelists, ...entrants.filter((id) => !duelists.includes(id))];
        const deal = assignTeams(duelists, participants, whatIfDice, { pairs: g.teamPairs || {} });
        const teams: [PlayerId[], PlayerId[]] = [deal.teams[0].memberIds, deal.teams[1].memberIds];
        const out = o.whatIf.generate(participants, teams, whatIfDice);
        if (!duelists.includes(out.winnerDuelist)) throw new Error('points: a what-if game must name one of the two duelists');
        rec.by = out.hostDecided ? 'host' : 'game';
        const event: WhatIfEvent = {
          duel: rec.index, participants, teams, winnerDuelist: out.winnerDuelist, podium: out.podium.slice(0, 3), teamMembers: [...out.teamMembers],
          ...(out.bot ? { bot: out.bot } : {}), ...(out.hostDecided ? { hostDecided: true } : {}),
        };
        night.whatIfs.push(event);
        played(participants);
        winner = out.winnerDuelist;
        if (o.pay) {
          const tx = new Tx(g);
          for (const [id, pts] of Object.entries(medalPoints(event, o.pay))) if (g.players?.[id]) tx.add(`players/${id}/partyPoints`, pts);
          paying = 'whatif';
          run(table, tx.plan());
          paying = null;
        }
      } else winner = coin();
      rec.winner = winner;

      // the calls: everyone who may, with the chance they do and the chance they are right
      const loser = winner === duelists[0] ? duelists[1] : duelists[0];
      // (each call is the real action's own plan; they are written to the table together: one caller's call is
      // nothing to another's)
      const cast: Plan = { updates: {}, events: [] };
      for (const id of eligible) {
        const u1 = callDice(), u2 = callDice();
        rec.callers.push({ id, u1, u2 });
        if (u1 >= callRate) continue;
        const plan = A.voteOnDuel(open, id, u2 < accuracy ? winner : loser, table.now);
        if (plan.error) throw new Error(`points: a call was refused: ${plan.error}`);
        Object.assign(cast.updates, plan.updates);
        cast.events.push(...plan.events);
      }
      if (Object.keys(cast.updates).length) run(table, cast);
      // nobody else is going to call: the host stops waiting (their button), so the duel can be settled
      if (voteStatus(table.game(), table.now).blocking) run(table, closeVoting(table.game()));
      return winner;
    },

    arena(table) { arenaPhase(table, 'tie'); },

    applied(before, after) {
      // a tied bid's game was picked, or gave way to the fallback
      const tb = before.currentTurn, ta = after.currentTurn;
      if (ta?.tieGame && !tb?.tieGame) night.ties.push({ duel: night.duels.length, tied: (ta.tiedBidders || []).length, goal: ta.minigameGoal || 'pick_one', game: ta.tieGame, fallback: false, paid: {} });
      else if (ta?.tieGame && tb?.tieGame && ta.tieGame !== tb.tieGame && night.ties.length) night.ties[night.ties.length - 1].fallback = true;
      // a Whack-an-Elf or Sketch-Off has its results: who came where
      const mb = before.minigame as PartyGame | undefined, ma = after.minigame as PartyGame | undefined;
      if (ma?.results && !mb?.results && ma.type in GAMES && ma.minigameGoal !== 'lab') {
        const use = ma.minigameGoal === 'duel' ? 'duel' : 'tie';
        night.parties.push({ use, at: use === 'duel' ? duelIx() : tieIx(), type: ma.type, ranking: [...(ma.results.ranking || [])], scoreOf: { ...(ma.results.scoreOf || {}) }, prize: ma.prize });
        if (use === 'duel') played(ma.participants || []);
      }
      const fought = ids.some((id) => num(after, id, 'duelsFought') !== num(before, id, 'duelsFought'));
      for (const id of ids) {
        const duel = num(after, id, 'duelsFought') - num(before, id, 'duelsFought');
        const call = callPoints(after.players?.[id]) - callPoints(before.players?.[id]);   // (what the calls were worth, not how many)
        const pts = num(after, id, 'partyPoints') - num(before, id, 'partyPoints');
        if (duel) credit(id, 'duel', duel);
        if (call) credit(id, 'call', call);
        if (pts) {
          const on = gameOn(before);
          night.kinds[on.game] = on.kind;
          credit(id, `game:${on.game}`, pts);
          const pair = on.use === 'duel' ? night.duels[duelIx()]?.duelists : arenaOf(before)?.duelists;
          night.lines.push({ use: on.use, at: on.use === 'duel' ? duelIx() : tieIx(), game: on.game, kind: on.kind, round: before.currentTurn?.duelSeries?.round ?? 1, id, points: pts, duelist: !!pair?.includes(id) });
          if (on.use === 'tie') { const tie = night.ties[night.ties.length - 1]; if (tie) tie.paid[id] = (tie.paid[id] || 0) + pts; }
          else { const d = night.duels[duelIx()]; if (d) d.paid[id] = (d.paid[id] || 0) + pts; }
        }
      }
      if (fought) inDuel = false;
    },

    done(game) {
      for (const id of ids) {
        const p = game.players![id];
        night.final[id] = { partyPoints: p.partyPoints || 0, votingWins: p.votingWins || 0, callPoints: callPoints(p), duelsFought: p.duelsFought || 0, score: partyScore(p) };
      }
    },
  };

  const it = steps({ settings: o.settings, names: strategies.map((s) => s.name), seed: o.seed, night: hooks });
  let s = it.next();
  while (!s.done) s = it.next(answer(strategies[Number(s.value.player.slice(1))], s.value));
  night.chips = s.value;
  return night;
}

/** Points a place game paid beyond one player a place: level scores share a place and each takes its full value
 *  (`placeRewards`). Read from the game's own ladder and scores; 0 for a game without them. */
function levelExtra(a: ArenaInstance, res: ArenaResult): number {
  const ladder = (a.config as { spectatorRewards?: unknown } | null)?.spectatorRewards;
  if (!Array.isArray(ladder) || !res.rewards?.length || !res.performance || !a.duelists) return 0;
  const scorers = res.performance.filter((p) => !a.duelists!.includes(p.playerId) && (p.score || 0) > 0).length;
  const strict = (ladder as number[]).slice(0, scorers).reduce((s, x) => s + (Number(x) || 0), 0);
  return res.rewards.reduce((s, r) => s + r.points, 0) - strict;
}

// ---- reading a night -----------------------------------------------------------------------------------

/** A night's points looked at another way, without playing it again. */
export interface Lens {
  /** Calls worked out afresh for this rate and accuracy (the night's own draws). */
  calls?: { rate: number; accuracy: number };
  /** Leave these sources out. */
  without?: (source: Source) => boolean;
  /** Pay each time the what-if game came up with this medal table. */
  medals?: MedalOption;
  /** Price the night again under other reward rules (points-rules.ts). Absent: the engine's own points. */
  rules?: Rules;
}
export interface Line { game: number; calls: number; duels: number; score: number }

/** Correct calls per player for any call rate and accuracy, on the night's own draws. */
export function callsAt(night: Night, rate: number, accuracy: number): Record<PlayerId, number> {
  const out: Record<PlayerId, number> = Object.fromEntries(night.ids.map((id) => [id, 0]));
  for (const d of night.duels) for (const c of d.callers) if (c.u1 < rate && c.u2 < accuracy) out[c.id] += 1;
  return out;
}

/** Each player's points by source through a lens: the engine's own, or priced again under the lens's rules; then
 *  the calls worked out afresh and a medal table laid over, when the lens asks. Nothing is left out here. */
export function sourcesOf(night: Night, lens: Lens = {}): Record<PlayerId, Partial<Record<Source, number>>> {
  const rate = lens.calls?.rate ?? night.callRate, accuracy = lens.calls?.accuracy ?? night.accuracy;
  const out: Record<PlayerId, Partial<Record<Source, number>>> = lens.rules ? priced(night, lens.rules, rate, accuracy) : Object.fromEntries(night.ids.map((id) => [id, { ...night.by[id] }]));
  if (lens.calls && !lens.rules) { const calls = callsAt(night, rate, accuracy), worth = callWorth(night.ids.length); for (const id of night.ids) { if (calls[id]) out[id].call = calls[id] * worth; else delete out[id].call; } }
  if (lens.medals) for (const e of night.whatIfs) for (const [id, pts] of Object.entries(medalPoints(e, lens.medals))) out[id]['game:whatif'] = (out[id]['game:whatif'] || 0) + pts;
  return out;
}

/** Each player's Party Score through a lens. With no lens it is the engine's own. */
export function scores(night: Night, lens: Lens = {}): Record<PlayerId, Line> {
  const by = sourcesOf(night, lens);
  const out: Record<PlayerId, Line> = {};
  for (const id of night.ids) {
    const line: Line = { game: 0, calls: 0, duels: 0, score: 0 };
    for (const [source, pts] of Object.entries(by[id]) as [Source, number][]) {
      if (lens.without?.(source)) continue;
      if (source === 'duel') line.duels += pts; else if (source === 'call') line.calls += pts; else line.game += pts;
    }
    line.score = exact(line.game + line.calls + line.duels);
    out[id] = line;
  }
  return out;
}
/** A night with a medal table laid over it: every player's Party Score had the what-if game paid that way. */
export const withMedals = (night: Night, option: MedalOption): Record<PlayerId, Line> => scores(night, { medals: option });

// (the whole score goes in as one number: it is exact (`exact`), where the three parts added up again in another order
// might not be when a calls-table place is split in thirds)
const asPlayers = (lines: Record<PlayerId, Line>) => Object.fromEntries(Object.entries(lines).map(([id, l]) => [id, { name: id, partyPoints: l.score }]));
/** The night's MVPs through a lens (the real `partyMvps`), and everyone at a place of three or better (`partyStandings`). */
export const mvps = (lines: Record<PlayerId, Line>): PlayerId[] => partyMvps(asPlayers(lines)).sort();
export const topThree = (lines: Record<PlayerId, Line>): PlayerId[] => partyStandings(asPlayers(lines)).filter((r) => r.place <= 3 && r.score > 0).map((r) => r.id).sort();
const same = (a: PlayerId[], b: PlayerId[]) => a.length === b.length && a.every((x, i) => x === b[i]);

/** Many nights of one table size, seeds `from`, `from + 1`, ... */
export function playNights(o: Omit<NightOptions, 'seed'> & { nights: number; from?: number }): Night[] {
  const { nights, from = 1, ...one } = o;
  return Array.from({ length: nights }, (_, i) => playNight({ ...one, seed: from * 100003 + i }));
}

const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const sumOf = (o: Record<string, number | undefined>) => Object.values(o).reduce((a: number, b) => a + (b || 0), 0);
const sorted = (xs: number[]) => [...xs].sort((a, b) => b - a);
const median = (xs: number[]) => { const s = sorted(xs), m = Math.floor(s.length / 2); return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

/** What a set of nights says, for the report and the checks. Every figure is per night unless it says otherwise. */
export function summarize(nights: Night[], lens: Lens = {}) {
  const n = nights[0].ids.length, N = nights.length;
  const all = nights.map((night) => scores(night, lens));
  // by source: points per player per night
  const bySource: Record<string, number> = { duel: 0, call: 0 };
  for (const night of nights) {
    const by = sourcesOf(night, lens);
    for (const id of night.ids) for (const [source, pts] of Object.entries(by[id]) as [Source, number][]) {
      if (lens.without?.(source)) continue;
      bySource[source] = (bySource[source] || 0) + pts;
    }
  }
  for (const k of Object.keys(bySource)) bySource[k] /= N * n;
  const total = sumOf(bySource);
  // spread
  const lines = all.map((l) => sorted(Object.values(l).map((x) => x.score)));
  const spread = {
    first: mean(lines.map((s) => s[0])), median: mean(lines.map(median)), last: mean(lines.map((s) => s[s.length - 1])),
    firstToLast: mean(lines.map((s) => s[0] - s[s.length - 1])), firstToMedian: mean(lines.map((s) => s[0] - median(s))),
    sharedMvp: mean(all.map((l) => (mvps(l).length > 1 ? 1 : 0))),
  };
  // duels
  const kinds: Record<string, number> = {}, games: Record<string, number> = {};
  let duels = 0, rounds = 0;
  for (const night of nights) for (const d of night.duels) {
    duels += 1; rounds += d.rounds;
    kinds[d.kind] = (kinds[d.kind] || 0) + 1 / N;
    games[d.game] = (games[d.game] || 0) + 1 / N;
  }
  return { players: n, nights: N, total, bySource, spread, duels: duels / N, kinds, games, rounds: rounds / N, lines: all };
}

/** How often taking a source away changes who is MVP, and who is in the top three. */
export function decides(nights: Night[], without: (source: Source) => boolean, lens: Lens = {}): { mvp: number; top3: number } {
  let mvp = 0, top3 = 0;
  for (const night of nights) {
    const full = scores(night, lens), less = scores(night, { ...lens, without });
    if (!same(mvps(full), mvps(less))) mvp += 1;
    if (!same(topThree(full), topThree(less))) top3 += 1;
  }
  return { mvp: mvp / nights.length, top3: top3 / nights.length };
}

export { mean, median, same, sumOf };
