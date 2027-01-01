// Which duel the two duellists actually play. The host lists the out-of-game duels at setup
// (rock-paper-scissors, thumb war…) and ticks which in-app mini-games may come up. Then, for
// each duel, either the defender picks one or the wheel picks — always the wheel when nobody
// is really defending (a yield duel between two challengers, a tiebreak). The V2 Under-16
// Exception overrides both: a duellist under 16 always picks (both under 16: the youngest; a
// tie: the defender). Players give an age only if they tick "under 16". Voting opens once
// the table knows what's being played. An in-app game settles the duel itself: everyone plays,
// the duellist who places higher wins, the rest earn party points as usual.
import { startDrawOff } from './drawoff';
import { pacedConfig } from './minigames/pace';
import { getDef, registered } from './minigames/registry';
import { arenaOf, handoff, payRewards, startArena } from './minigames/runtime';
import type { GameDefinition } from './minigames/contracts';
import { assignTeams, recordPairs } from './minigames/engines/teams';
import { GAMES } from './party';
import type { PartyType } from './party';
import { startPartyGame } from './partyflow';
import type { Rng } from './rng';
import { atTable, fairRoster, recordSatOut } from './roster';
import { BETS } from './scoring';
import { config, gremlinKinds } from './settings';
import { nameOf } from './names';
import { refuse, SERVER_TIME, Tx } from './tx';
import type { DuelTableGames, Game, Plan, PlayerId, Turn } from './types';
import { voteStatus } from './voting';

export { DEFAULT_DUEL_GAMES } from './settings';
export const SPIN_MS = 4800;
/** After it stops, the wheel stays up, landed, this long (so the room sees where it landed) before the game's name takes over. */
export const WHEEL_HOLD_MS = 1600;

/** The in-app duel games: the party games (everyone plays), AI Art Critic (the two duelists draw), and
 *  any registered runtime game (core/minigames, by its id). */
export type DuelApp = PartyType | 'draw_off' | (string & {});
const BUILT_IN: Record<string, { label: string; emoji: string }> = { ...GAMES, draw_off: { label: 'AI Art Critic', emoji: '🎨' } };
export function duelAppInfo(app: DuelApp | undefined): { label: string; emoji: string } | undefined {
  if (!app) return undefined;
  return BUILT_IN[app] ?? getDef(app);
}

export interface DuelGameOption { name: string; kind: 'table' | 'app'; app?: DuelApp }
export interface DuelGameChoice extends DuelGameOption { via: 'picker' | 'wheel' }
export interface WheelSpin { options: DuelGameOption[]; index: number; spunAt: number | typeof SERVER_TIME }

/** Who plays an in-app duel game with `players` at the table: the duelists captain two teams of everyone,
 *  everyone plays for themselves (the better-placed duelist wins), or only the two duelists do. */
export type WhoPlays = 'teams' | 'everyone' | 'duelists';
export function whoPlays(app: DuelApp | undefined, players: number): WhoPlays | null {
  if (!app) return null;
  if (app === 'draw_off') return 'duelists';
  if (app in GAMES) return 'everyone';
  const def = getDef(app);
  if (!def) return null;
  // a team game that is also a race of two (Snowboard Cross) is that race at a table too small for teams
  if (def.supportedModes.includes('captain_teams') && (players >= TEAM_TABLE || !def.supportedModes.includes('direct_duel'))) return 'teams';
  return players >= 3 && def.supportedModes.includes('party_with_duelists') ? 'everyone' : 'duelists';
}
/** In words, for a picker's small print. */
export const WHO_PLAYS: Record<WhoPlays, string> = { teams: 'in teams: everyone plays', everyone: 'everyone plays', duelists: 'just the two duelists' };

/** The most people an in-app game holds, the duelists included (undefined: the whole table). */
export function maxPlayers(app: DuelApp | undefined): number | undefined {
  if (!app || app === 'draw_off') return undefined;
  return app in GAMES ? GAMES[app as PartyType].maxPlayers : getDef(app)?.maxPlayers;
}
/** A team game played as a series at a table bigger than it holds: how many rounds at most (undefined: one game). */
export const seriesOf = (app: DuelApp | undefined): number | undefined => (app && !(app in GAMES) ? getDef(app)?.bestOf : undefined);
/** Who plays, in words, at a table of `players`: a table bigger than the game holds takes turns. */
export function whoPlaysLine(app: DuelApp | undefined, players: number): string {
  const who = whoPlays(app, players) ?? 'everyone';
  const max = maxPlayers(app);
  if (who === 'duelists' || !max || players <= max) return WHO_PLAYS[who];
  const of = seriesOf(app);
  if (of) return `in teams: best of ${of}, ${max} a round, a new crew each round`;
  return who === 'teams' ? `in teams: ${max} play, the rest back a side` : `${max} play, the rest back a side`;
}
/** The players of this duel's in-app game when the table is bigger than it holds (null: everyone it is for). */
export function duelRoster(game: Game, app: DuelApp | undefined, duelists: PlayerId[]): PlayerId[] | null {
  const who = whoPlays(app, atTable(game, duelists).length);
  return who === 'teams' || who === 'everyone' ? fairRoster(game, duelists, maxPlayers(app)) : null;
}
/** Once the duel's game is known: who plays it, so the rest know they are watching before they back a side. */
function withRoster(tx: Tx, game: Game, choice: DuelGameChoice): Tx {
  const t = game.currentTurn!;
  const roster = choice.kind === 'app' ? duelRoster(game, choice.app, [t.challengerId!, t.defenderId!]) : null;
  if (!roster) return tx;
  tx.set('currentTurn/duelRoster', roster);
  const of = seriesOf(choice.app);
  // a team game at a table too big for it: best of three, a new crew each round, so more of the table plays
  return of ? tx.set('currentTurn/duelSeries', { of, toWin: Math.floor(of / 2) + 1, round: 1 }) : tx;
}

/** A team game needs someone on each captain's team. */
export const TEAM_TABLE = 4;

/** The whole-table games that come up when the host ticked none themselves (settings.duelTableGames):
 *  the team games (if the table is big enough for teams), or every game but AI Art Critic (it needs a critic set up). */
export function tableGames(mode: DuelTableGames, players: number): DuelApp[] {
  if (mode === 'off') return [];
  const defs = registered();
  const teams = players >= TEAM_TABLE ? defs.filter((d) => d.supportedModes.includes('captain_teams')).map((d) => d.id) : [];
  if (mode === 'teams') return teams;
  const rest = defs.filter((d) => !d.supportedModes.includes('captain_teams') || (players < TEAM_TABLE && d.supportedModes.includes('direct_duel'))).map((d) => d.id);
  return [...teams, ...rest, ...(Object.keys(GAMES) as PartyType[])];
}

/** The in-app games this game's duels can be: the ones the host ticked, else what duelTableGames says.
 *  Either way a team game waits for a table big enough for teams. */
export function duelApps(game: Game): DuelApp[] {
  const cfg = config(game.settings);
  const players = Object.keys(game.players || {}).length;
  if (!cfg.duelAppsGiven) return tableGames(cfg.duelTableGames, players);
  // (a prototype is never a duel's or a tie's game, whatever list a room was made with: minigames/registry.ts)
  return cfg.duelAppGames.filter((a) => !getDef(a)?.preview && (players >= TEAM_TABLE || whoPlays(a, players) !== 'teams'));
}

/** Are chip bets being taken on this duel (settings.spectatorBets)? Only with enough spectators for a
 *  pool to mean something, and never on a duel the spectators play in themselves (a team game, or one
 *  the whole table plays: a bettor could play to lose), unless `voter` is sitting that game out (the table is
 *  bigger than the game holds: currentTurn.duelRoster). Otherwise a call is a free vote. */
export function betsOpen(game: Game, voter?: PlayerId): boolean {
  const t = game.currentTurn;
  if (!t || t.phase !== 'duel' || t.isTiebreak || !config(game.settings).spectatorBets) return false;
  const players = Object.keys(game.players || {}).length;
  if (players - 2 < BETS.minSpectators) return false;
  const who = t.duelGame?.kind === 'app' ? whoPlays(t.duelGame.app, players) : null;
  if (who !== 'teams' && who !== 'everyone') return true;
  if (t.duelSeries) return false;   // a series: a new crew each round, so most of the table plays in it
  // the table plays: only someone sitting this one out may stake a chip, and only with enough of them for a pool
  const roster = t.duelRoster;
  if (!roster || !voter || roster.includes(voter)) return false;
  return Object.keys(game.players || {}).filter((id) => !roster.includes(id)).length >= BETS.minSpectators;
}

/** AI Art Critic drawn on paper is a fight in the room like any other (settings.criticDraw): the phones only take the photos. */
const onPaper = (game: Game, app?: DuelApp) => app === 'draw_off' && config(game.settings).criticDraw === 'paper';

/** The room duels still to have their turn: with fights in the room they come round in lots, none a second time until
 *  each has been fought once. (With the phones' games mixed in, the list is the host's whole list, as ever.) */
function roomTurns(game: Game, names: string[]): string[] {
  if (config(game.settings).fightGames !== 'room') return names;
  const fought = (n: string) => Object.values(game.roomPlayed || {}).filter((x) => x === n).length;
  const least = Math.min(...names.map(fought));
  return names.filter((n) => fought(n) === least);
}
/** Note a room duel as fought. */
const noteRoom = (tx: Tx, game: Game, choice: DuelGameOption): Tx =>
  ((choice.kind === 'table' || onPaper(game, choice.app)) && config(game.settings).fightGames === 'room' ? tx.set('roomPlayed', [...Object.values(game.roomPlayed || {}), choice.name].slice(-120)) : tx);

/** Everything the duel could be: the host's list + the in-app games (ticked, or the table's default). */
export function duelOptions(game: Game): DuelGameOption[] {
  const cfg = config(game.settings);
  // a bot cannot arm-wrestle: with one in the duel only the app's games are on the list, and if there are none (a
  // tie-break duel, or the host has them all off) the room tosses a coin (`botDuel`, core/hostauto.ts)
  const bot = botDuel(game);
  const paper = !bot && !game.currentTurn?.isTiebreak && cfg.fightGames === 'room' && onPaper(game, 'draw_off') && duelApps(game).includes('draw_off') ? duelAppInfo('draw_off')!.label : null;
  const turns = bot ? [] : roomTurns(game, paper ? [...cfg.duelGames, paper] : cfg.duelGames);
  const table = turns.filter((n) => n !== paper).map((name) => ({ name, kind: 'table' as const }));
  // not for a tiebreak duel: its winner goes on to the real duel rather than being settled like one
  // fights in the room: the phones' games are for ties, bonus rounds and yield duels (the Opener watches two others
  // fight for it), unless there is no room duel to fight
  const inRoom = cfg.fightGames === 'room' && turns.length > 0 && !game.currentTurn?.isYieldDuel;
  const apps = game.currentTurn?.isTiebreak ? []
    : inRoom ? (paper && turns.includes(paper) ? [{ name: paper, kind: 'app' as const, app: 'draw_off' as DuelApp }] : [])
    : duelApps(game).filter((a) => duelAppInfo(a) && !(a === 'draw_off' && paper && turns.length && !turns.includes(paper))).map((app) => ({ name: duelAppInfo(app)!.label, kind: 'app' as const, app }));
  const all = bot && !apps.length ? [{ name: COIN_TOSS, kind: 'table' as const }] : [...table, ...apps];
  // a tie was just settled by one of these: the duel is another, when there is another
  const tie = game.currentTurn?.tieGame;
  const fresh = tie ? all.filter((o) => !('app' in o) || o.app !== tie) : all;
  return fresh.length ? fresh : all;
}

/** The duel a bot settles when it cannot play one of the app's games. */
export const COIN_TOSS = 'Coin toss';
/** Is one of this turn's duelists a bot? */
export function botDuel(game: Game): boolean {
  const t = game.currentTurn;
  return !!t && [t.challengerId, t.defenderId].some((id) => !!id && !!game.players?.[id]?.isBot);
}

export const UNDER = 16;
const youngAge = (game: Game, id?: PlayerId) => {
  const age = id ? game.players?.[id]?.age : undefined;
  return typeof age === 'number' && age < UNDER ? age : null;
};

/** Who picks this duel's game (null = the wheel). Under-16s first, then the house rule. */
export function duelPicker(game: Game): PlayerId | null {
  const t = game.currentTurn;
  if (!t?.challengerId || !t.defenderId) return null;
  const c = youngAge(game, t.challengerId), d = youngAge(game, t.defenderId);
  if (c != null && (d == null || c < d)) return t.challengerId;
  if (d != null) return t.defenderId;
  const cfg = config(game.settings);
  return cfg.duelPick === 'wheel' || t.isYieldDuel || t.isTiebreak ? null : t.defenderId;
}

/** Does this duel still need its game, and who decides it? null = nothing to decide. */
export function duelGameStep(game: Game): null | 'picker' | 'wheel' {
  const t = game.currentTurn;
  const cfg = config(game.settings);
  if (!t || t.phase !== 'duel' || t.duelGame || cfg.duelPick === 'off' || !duelOptions(game).length) return null;
  return duelPicker(game) ? 'picker' : 'wheel';
}

/** The picker (the defender, or an under-16 duellist) picks from the list — or asks for a spin. */
export function chooseDuelGame(game: Game, pid: PlayerId, index: number, now?: number): Plan {
  if (duelGameStep(game) !== 'picker' || duelPicker(game) !== pid) return refuse('Not your pick');
  const option = duelOptions(game)[index];
  if (!option) return refuse('Pick one of the duels');
  const choice: DuelGameChoice = { ...option, via: 'picker' };
  const tx = noteRoom(withRoster(new Tx(game).claim('currentTurn/duelGame', choice), game, choice), game, choice);
  if (now != null) tx.set('currentTurn/duelGameAt', now);   // (an in-app game it picked starts a moment later: hostauto.ts)
  return tx.event(`🎯 ${name(game, pid)} picks ${option.name}`, 'duel').plan();
}

/** Spin the wheel (the host when the wheel decides; or the picker's "let the wheel pick"). */
export function spinDuelGame(game: Game, ctx: { now: number; rng: Rng }, by?: PlayerId): Plan {
  const step = duelGameStep(game);
  if (!step) return refuse('Nothing to spin for');
  if (by && (step !== 'picker' || duelPicker(game) !== by)) return refuse('Not your pick');
  const options = duelOptions(game);
  const index = Math.floor(ctx.rng() * options.length);
  const choice: DuelGameChoice = { ...options[index], via: 'wheel' };
  const wheel: WheelSpin = { options, index, spunAt: ctx.now };
  return noteRoom(withRoster(new Tx(game).claim('currentTurn/duelGame', choice), game, choice), game, choice).set('currentTurn/wheel', wheel)
    .event(`🎡 The wheel spins… ${options[index].name}!`, 'duel').plan();
}

/** An in-app duel game: the host starts it once the table has voted. */
/** Games with no practice round: Ring Toss opens with a few throws of its own that do not count; Snowboard Cross
 *  is a knockout of several races, where a practice would be one more race that counts for nothing. */
const OWN_PRACTICE = new Set(['reindeer_ring_toss', 'north_pole_snowboard_cross']);

export function startDuelApp(game: Game, ctx: { now: number; rng: Rng }): Plan {
  const t = game.currentTurn;
  if (!t || t.phase !== 'duel' || t.duelGame?.kind !== 'app' || !t.duelGame.app) return refuse('No mini-game to start');
  if (getDef(t.duelGame.app)?.preview) return refuse('That game is a prototype: it cannot settle a duel');
  if (voteStatus(game, ctx.now).blocking && t.voteEndsAt != null) return refuse('Waiting for votes');
  const tx = new Tx(game).claim('currentTurn/duelAppStartedAt', ctx.now).set('currentTurn/voteClosed', true);
  const duelists: [PlayerId, PlayerId] = [t.challengerId!, t.defenderId!];
  if (t.duelGame.app === 'draw_off') startDrawOff(tx, duelists, ctx);
  else if (getDef(t.duelGame.app)) {
    const def = getDef(t.duelGame.app)!;
    // the duelists always play, even one whose phone is away right now (they'd lose the gift without a throw)
    // (a table bigger than the game holds: the roster picked when the game was, less anyone who has left since)
    const roster = t.duelRoster?.filter((id) => !!game.players?.[id]);
    const everyone = roster ? [...new Set([...duelists, ...roster])] : atTable(game, duelists);
    if (roster) recordSatOut(tx, everyone);
    const started = startRuntimeGame(tx, game, def, duelists, everyone, ctx);
    if (started.error) return refuse(started.error);
  } else startPartyGame(tx, t.duelGame.app as PartyType, 'duel', duelists, ctx, t.duelRoster?.filter((id) => !!game.players?.[id]));
  return tx.plan();
}

/** Start a runtime game for two sides (`pair`: a duel's duelists, or the two people of a tied bid) and whoever
 *  else plays: in teams they captain, everyone for themselves (3+ at the table), or just the two. Without a pair
 *  (a tie of three or more) everyone is scored: a free-for-all (`extra`: more of the game's config, for a bonus round). The instructions and the practice round as set. */
export function startRuntimeGame(tx: Tx, game: Game, def: GameDefinition, pair: [PlayerId, PlayerId] | null, players: PlayerId[], ctx: { now: number; rng: Rng }, extra?: Record<string, unknown>): { error?: string } {
  const arenaConfig = def.id === 'pass_the_gremlin' ? { challenges: gremlinKinds(config(game.settings).gremlinChallenges), ...extra } : extra;
  const briefing = config(game.settings).readyCheck;   // the instructions first, and everyone says when they are ready
  // the first time this game comes up tonight: a short go with nothing at stake, then for real
  const practice = config(game.settings).practiceRound && !game.triedGames?.[def.id] && !OWN_PRACTICE.has(def.id);
  tx.set(`triedGames/${def.id}`, true);
  const paced = pacedConfig(game.settings, def.id, arenaConfig);
  if (!pair) return startArena(tx, def.id, { mode: 'free_for_all', participants: players, config: paced, briefing, practice }, ctx);
  const everyone = [...new Set([...pair, ...players])];
  if (whoPlays(def.id, everyone.length) === 'teams') return startTeams(tx, game, def, pair, everyone, ctx, { briefing, practice });
  // everyone plays if it can resolve the two that way (3+ at the table), else just the two
  const party = everyone.length >= 3 && def.supportedModes.includes('party_with_duelists');
  return startArena(tx, def.id, { mode: party ? 'party_with_duelists' : 'direct_duel', participants: party ? everyone : pair, duelists: pair, config: paced, briefing, practice }, ctx);
}

/** A team game: the duelists captain, the engine deals everyone else out (splitting past teammates). */
function startTeams(tx: Tx, game: Game, def: GameDefinition, duelists: [PlayerId, PlayerId], players: PlayerId[], ctx: { now: number; rng: Rng }, o: { briefing: boolean; practice: boolean }) {
  const table = [...new Set([...duelists, ...players])];
  const deal = assignTeams(duelists, table, ctx.rng, { pairs: game.teamPairs || {} });
  tx.set('teamPairs', recordPairs(deal.teams, game.teamPairs || {}));
  // uneven teams: a bot makes up the short team's numbers (runtime.ts `startArena`); its captain can choose to play
  // one short instead while the instructions are up
  const [a, b] = deal.teams;
  const short = a.memberIds.length < b.memberIds.length ? a : b.memberIds.length < a.memberIds.length ? b : null;
  const fill = short ? short.captainId : undefined;
  return startArena(tx, def.id, { mode: 'captain_teams', participants: table, duelists, config: pacedConfig(game.settings, def.id, { teams: deal }), ...o, fill }, ctx);
}

/** A finished mini-game's ending has been on the screens: back to the duel (runtime handoff), or, in a series
 *  nobody has won yet, the next round with a new crew: whoever has sat out the most plays, the duelists stay. */
export function afterArena(game: Game, ctx: { now: number; rng: Rng }): Plan {
  const a = arenaOf(game), t = game.currentTurn, s = t?.duelSeries;
  const def = getDef(a?.gameId);
  const w = a?.result?.status === 'resolved' ? a.result.duel?.winningDuelistId : undefined;
  if (!a || !t || !s || !def || t.phase !== 'minigame_arena' || a.practice || !a.duelists || !w || !a.duelists.includes(w)) return handoff(game, ctx.now);
  const wins = { ...(s.wins || {}), [w]: (s.wins?.[w] || 0) + 1 };
  if (wins[w] >= s.toWin || s.round >= s.of) return handoff(game, ctx.now);
  const tx = new Tx(game).claim(`currentTurn/seriesPlayed/r${s.round}`, a.instanceId);
  payRewards(tx, a);
  const duelists = a.duelists;
  const roster = fairRoster(game, duelists, def.maxPlayers) ?? atTable(game, duelists);
  recordSatOut(tx, roster);
  tx.set('currentTurn/duelSeries', { ...s, round: s.round + 1, wins }).set('currentTurn/duelRoster', roster);
  const started = startTeams(tx, game, def, duelists, roster, ctx, { briefing: config(game.settings).readyCheck, practice: false });
  if (started.error) return refuse(started.error);
  return tx.event(`Round ${s.round + 1} of ${s.of}: ${name(game, duelists[0])} ${wins[duelists[0]] || 0}, ${name(game, duelists[1])} ${wins[duelists[1]] || 0}. New crews!`, 'duel').plan();
}

/** The in-app game says who won; the host resolves the duel with it. */
export const duelAppWinner = (t: Turn | null | undefined) => (t?.phase === 'duel' ? t.duelGameWinner ?? null : null);

const name = (game: Game, id: PlayerId) => nameOf(game, id, 'Someone');
