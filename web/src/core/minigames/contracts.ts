// The mini-game platform's contracts (yule_duel_agent_spec_updated.md, M1). A game is a pure
// definition: config, initial state, action validation, a reducer, deadlines, per-viewer views and
// a result. The runtime (runtime.ts) runs any registered definition the same way, inside the room
// server: one action at a time, server deadlines, ids and versions on every action. A game never
// moves gifts or chips: it returns a result, and the duel (handoff.ts) acts on it only when it is
// `resolved` with a nominated winning duelist. Nothing here is about Christmas.
import type { Rng } from '../rng';
import type { PlayerId } from '../types';
import type { CompatibilityManifest } from './stubs';

export type GameCategory =
  | 'real_time_action' | 'strategy_bluffing' | 'creative_funny' | 'team_based' | 'party_social'
  | 'puzzle_brain' | 'physical_coordination' | 'cross_device' | 'asymmetric_cooperative';
export type MatchMode = 'direct_duel' | 'free_for_all' | 'party_with_duelists' | 'captain_teams' | 'cooperative';
/** `briefing`: the instructions are up and the game holds still until everyone has said they are ready (runtime.ts). */
export type Lifecycle = 'briefing' | 'active' | 'paused' | 'completed' | 'cancelled';
export type ResultStatus = 'resolved' | 'requires_tiebreaker' | 'no_contest' | 'cancelled';

export interface DuelResolution {
  duelists: [PlayerId, PlayerId];     // nominated by the experience
  winningDuelistId?: PlayerId;
  losingDuelistId?: PlayerId;
  resolutionReason?: string;
}

export interface GameResult {
  gameId: string;
  instanceId: string;
  status: ResultStatus;
  mode: MatchMode;
  duel?: DuelResolution;
  winners: PlayerId[];
  losers: PlayerId[];
  placements?: { playerId: PlayerId; rank: number }[];
  performance?: { playerId: PlayerId; score?: number; contribution?: number }[];
  /** Experience rewards the game recommends (e.g. the winning team's share). The game never applies
   *  them: the experience does (here: Party points, in handoff), separately from chips and gifts. */
  rewards?: { playerId: PlayerId; points: number; reason?: string }[];
  metrics?: Record<string, unknown>;
  /** The medallists, gold first (up to three), for a game that names them; `metrics.podiumTags` may add a note per player (a time). */
  podium?: PlayerId[];
  scoringPolicyVersion?: string;
  reason: string;
}

/** What a definition is told about the match it runs in. */
export interface MatchCtx {
  instanceId: string;
  mode: MatchMode;
  participants: PlayerId[];           // everyone playing
  duelists?: [PlayerId, PlayerId];    // the two whose duel this settles (direct_duel, party_with_duelists)
  connected: (pid: PlayerId) => boolean;
  now: number;
  rng: Rng;
  /** How well a simulated hand plays, 0 (a beginner) to 1 (an expert): the room's bots (core/bots.ts `skill01`).
   *  Absent (a simulator, a test): the game's own steady hand. `offers` may use it; nothing else does. */
  skill?: number;
}

/** A server deadline, in server time. The runtime keeps them; a pause stores what's left. */
export interface Deadline { id: string; at: number }

/** What a step of the game produces. `deadlines` replaces the pending ones (omit: unchanged).
 *  State is stored like the rest of the game: empty objects vanish, so read it defensively. */
export interface Transition<S> {
  state: S;
  events?: string[];
  deadlines?: Deadline[];
  result?: GameResult;                // set once: the game is over
}

export type Check<A> = { ok: true; action: A } | { ok: false; error: string };

export interface GameDefinition<C = unknown, S = unknown, A = unknown> {
  id: string;
  version: string;
  label: string;
  emoji: string;
  rules: string;
  categories: GameCategory[];
  supportedModes: MatchMode[];
  /** The most people it holds when the table plays (the duelists included). A bigger table takes turns: core/roster.ts. */
  maxPlayers?: number;
  /** At a table bigger than `maxPlayers`, a duel is this many rounds at most, each with a new crew (the duelists
   *  stay): the first to win more than half takes the duel (core/duelgame.ts: afterArena). */
  bestOf?: number;
  /** A team one short always plays with its bot: its captain is not offered playing one short (runtime.ts: `arenaFill`).
   *  For a game that is not level between teams of different sizes. */
  alwaysFill?: boolean;
  /** How far ahead `who` is right now: -1 (losing badly) to 1 (winning easily), 0 level. A bot that plays as the
   *  people do uses it to keep a game close: it eases off when ahead and tries harder behind (core/bots.ts `botPlay`).
   *  For a game where counting presses says little about who is winning. */
  standing?(state: S, who: PlayerId): number;
  /** Its free-for-all gives every player a score, so it can settle a tied bid between any number (core/tiegame.ts). */
  ranksAll?: boolean;
  /** A prototype: not one of the registered games (`registered()` leaves it out, so Setup, the wheel, the duel lists and
   *  the rule pages never see it). Only the Game Lab of a room with `previewGames` can start it (core/minigames/lab.ts). */
  preview?: true;
  compatibility: CompatibilityManifest;
  validateConfig(raw: unknown): C;
  /** With gift stakes, may this mode always produce one winning duelist (directly or by its tiebreak)? */
  canAlwaysResolve(mode: MatchMode, config: C, players: number): { ok: true } | { ok: false; reason: string };
  createInitialState(ctx: MatchCtx, config: C): Transition<S>;
  /** Shape, actor and timing checks for an action from `who` (never trust a client's score or result). */
  validateAction(ctx: MatchCtx, state: S, who: PlayerId, action: unknown): Check<A>;
  reduce(ctx: MatchCtx, state: S, who: PlayerId, action: A): Transition<S>;
  onDeadline(ctx: MatchCtx, state: S, deadlineId: string): Transition<S>;
  /** The host paused the game for `ms` and has resumed it: every time the state holds, moved on by that
   *  much. Only for a game whose state is settled by the clock (a belt, a punch in the air); the runtime
   *  moves the deadlines itself. Without it a paused belt would jump ahead by the length of the pause. */
  shiftTime?(state: S, ms: number): S;
  /** Optional. May someone at the table who is not playing send `action` now (a vote by the whole room)? Without
   *  `action`: is anything open to them now (their phone shows the game's card, the table offers what `offers` says).
   *  Absent: never. The runtime asks it only of a player at the table, never of a stranger; `validateAction` still checks the action. */
  openTo?(state: S, action?: unknown): boolean;
  /** Optional. May a player in the game send `action` while the instructions are still up (something chosen before the
   *  start: a rider's look)? Absent: nothing is taken until the game starts. `validateAction` still checks the action,
   *  and it must not start clocks: the game is standing still. */
  beforeStart?(action: unknown): boolean;
  /** Example actions `who` could take now (the simulator and the table's offers press these). */
  offers(ctx: MatchCtx, state: S, who: PlayerId): A[];
  projectForPlayer(state: S, pid: PlayerId, now: number): unknown;
  projectForTv(state: S, now: number): unknown;
  projectForHost(state: S, now: number): unknown;
}
