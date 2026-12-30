import type { DuelGameChoice, WheelSpin } from './duelgame';
// The game state as stored at games/{roomCode} in the Realtime Database.
// Every field is optional where the database may omit it (RTDB drops empty objects/nulls).

export type PlayerId = string;
export type GiftId = string;
export const MISFIT = 'misfit' as const;
export type Owner = PlayerId | typeof MISFIT;

export type GamePhase = 'lobby' | 'main' | 'endgame' | 'ended';
export type DividendRule = 'everyone' | 'defenders' | 'nobody';
// Ties are always settled by a whole-table party game. 'random' / 'draw_off' / 'minigame' are only
// read from older saved games (config() maps them).
export type DuelTableGames = 'teams' | 'all' | 'off';
export type PartyPrize = 'points_chips' | 'points' | 'none';

export type GremlinChallenges = 'mixed' | 'quick_math' | 'memory_flash' | 'perfect_timing';

/** A note on one room duel, by name (the list of what is played is `duelGames`). */
export interface RoomGameNote { name: string; how?: string; call?: boolean }

export interface Settings {
  /** The day the party is on, when the game is made ahead of it (the room's clock, ms; core/ahead.ts). The room
   *  server keeps such a game until then, and only takes a day within its limits. */
  playOn?: number;
  /** What the game aims to last (core/bonus.ts): the room adds bonus rounds when it is on course to end well short. */
  gameLength?: import('./bonus').GameLength;
  /** Which game is played: the full one (bids and duels), or a classic exchange, plain or with a duel for every steal (core/classic.ts). */
  style?: import('./classic').Style;
  /** Classic: a gift stolen this often stays where it is (0: never). */
  stealLimit?: number;
  /** Classic: how many steals one turn may hold before somebody has to open (0: no cap). */
  stealsPerTurn?: number;
  /** Classic: the first player drawn may swap with anyone once every gift is open. */
  finalSwap?: boolean;
  practiceOnly?: boolean; // set only by the public practice room factory
  publicChips?: boolean;
  /** The host lets each new name in, in the lobby too (after the start that is always so: core/door.ts). */
  joinApproval?: boolean;
  /** Bots stay for the whole night (they bid, open a made-up gift, call duels). Only the server sets it, from its
   *  own configuration: it is for the person running the server, never something a room's creator can ask for. */
  fullBots?: boolean;
  /** The Game Lab lists the prototype games. Only the server sets it, from its own configuration (`JB_PREVIEW_GAMES=1`,
   *  or the debug API): never something a room's creator can ask for (`sanitizeSettings` drops it). */
  previewGames?: boolean;
  startingChips?: number;          // absent = variable (10, or 12 for 11+ players)
  maxReprisalDepth?: number;
  maxBid?: number;
  maxWinnerPayout?: number;
  loserDividendRule?: DividendRule;
  taxThreshold?: number;
  baseCost?: number;
  partyPrize?: PartyPrize;
  spectatorBets?: number;          // 0 = off, 1 = each vote stakes 1 chip
  voteWindow?: number;             // seconds the host waits for duel votes (0 = no wait)
  /** What the host said of their room duels (Setup's "Add your own game"): how each is won, and whether it works on a call. */
  roomGames?: RoomGameNote[];
  /** Gifts are entered in the lobby and unwrapped on screen (a video-call night: core/pledge.ts). */
  giftsAhead?: boolean;
  duelGames?: string | string[];   // out-of-game duels the host listed, one per line ("" = none: RTDB drops empty arrays)
  duelAppGames?: import('./duelgame').DuelApp[];  // in-app mini-games that may come up as the duel
  duelPick?: 'defender' | 'wheel' | 'off';
  /** Which whole-table games come up for a regular duel when the host ticked none themselves: the team games
   *  (the default: everyone is on a duelist's team), every whole-table game, or none. */
  duelTableGames?: DuelTableGames;
  /** Fights over a gift: `room`, played in the room (the phones' games settle ties and fill bonus rounds); `any`, everything ticked. */
  fightGames?: 'room' | 'any';
  /** AI Art Critic: the two draw on their phones, or on paper and photograph it (a fight in the room, then). */
  criticDraw?: 'phone' | 'paper';
  /** Pass the Gremlin's challenges: all three in turn, or just one kind. */
  gremlinChallenges?: GremlinChallenges;
  readyCheck?: boolean;
  /** `relaxed`: more time in the mini-games (minigames/pace.ts). */
  pace?: 'normal' | 'relaxed';
  /** The first time a mini-game comes up in a night it is played for a moment with nothing at stake, then for real. */
  practiceRound?: boolean;
  /** The how-to-play film plays on the shared screen after Start. Setup turns it on; a room made without the setting has none. */
  openingFilm?: boolean;
  autoDraw?: boolean;               // the room draws the next name and ends the game (settings.ts)
  aiCriticEnabled?: boolean;       // (games from before AI Art Critic became a duel game)
  aiCriticUrl?: string;
  /** AI Art Critic's judge (core/critics.ts): a company with the host's own key (given to the room server, never
   *  stored), the local critic, or the operator's own endpoint ('custom'). 'ollama': older games, the local critic. */
  aiCriticBackend?: import('./critics').CriticId | 'ollama';
  /** Who reads the critic's review out (core/criticVoice.ts): a player, or an ElevenLabs voice with the host's key. */
  criticVoice?: 'text' | import('./criticVoice').CriticVoice;
  /** Written by the room server when a room picks 'custom' (what the operator configured); never taken from a request
   *  (`sanitizeSettings` drops it). */
  aiCriticCustom?: import('./critics').CustomCritic;
}

/** A new name waiting for the host to let them in (core/door.ts). */
export interface Knock { name: string; at: number; age?: number; avatar?: string;
  /** They say they are this player, on another device: let in, they take that seat (core/door.ts; the lobby only). */
  claims?: PlayerId }

export interface Player {
  name: string;
  chips: number;
  giftId?: GiftId | null;
  ownerUid?: string;
  connected?: boolean;
  joinedAt?: number;
  age?: number;                    // only for under-16s (the Under-16 Exception); adults aren't asked
  avatar?: string;                 // the avatar they picked (core/avatars.ts); else one follows from the name
  isBot?: boolean;
  /** Only in what a screen is sent: a bot helping a short team in the game on now. It is never in the room's own players. */
  fillIn?: boolean;
  duelWins?: number;
  duelLosses?: number;
  votingWins?: number;            // right calls, counted
  /** What the right calls are worth in Party Score (core/scoring.ts `callWorth`); absent: one point each. */
  callPoints?: number;
  duelsFought?: number;           // duels this player was in (each is +1 Party Score: playing counts)
  votingLosses?: number;
  partyPoints?: number;
}

export interface Gift {
  name: string;
  ownerId: Owner;
  naughtyLevel: number;
  misfitOrder?: number;
  createdAt?: number;
  /** Classic: how many times it has been stolen (core/classic.ts). */
  steals?: number;
}

/** A sealed bid; in a projection, someone else's bid before the reveal is { amount: 0, sealed: true }. */
export interface Bid { amount: number; submittedAt?: number; sealed?: true }
export interface DuelVote { playerId?: PlayerId; votedFor: PlayerId; stake?: number; timestamp?: number }

export type TurnPhase =
  | 'naming' | 'unwrapping' | 'bidding' | 'reveal' | 'yield_choice' | 'duel_pending' | 'yield_pending' | 'tiebreaker_pending'
  | 'duel' | 'reprisal' | 'keep_choice' | 'minigame_party' | 'minigame_draw_off' | 'minigame_arena'
  | 'classic_choice' | 'classic_final'
  | 'endgame_choice' | 'endgame_steal_select' | 'endgame_bidding' | 'endgame_reveal' | 'endgame_nobids';

/** One turn record; which fields are set depends on `phase` (mirrors what the pages write). */
export interface Turn {
  phase: TurnPhase;
  // main-game turn
  openerId?: PlayerId;
  activePlayerId?: PlayerId;
  giftId?: GiftId;
  bids?: Record<PlayerId, Bid>;
  openerChoice?: 'fight' | 'yield';
  selectedC1?: PlayerId; selectedC2?: PlayerId;       // yield_choice
  yieldC1?: PlayerId; yieldC2?: PlayerId;             // yield_pending
  tiebreakerC1?: PlayerId; tiebreakerC2?: PlayerId;   // tiebreaker_pending
  tiedBidders?: PlayerId[];
  /** `unwrapping` (gifts entered beforehand: core/pledge.ts): when the unwrap began on every screen. */
  unwrapAt?: number;
  /** The gift being unwrapped: whose it is (server only), and in a view its name and photo instead (core/pledge.ts). */
  unwrap?: { giver?: PlayerId; name?: string; about?: string; photo?: string };
  minigameGoal?: 'pick_one' | 'pick_two';
  /** The game that settles (or settled) this turn's tie; the duel after it is another (core/tiegame.ts). */
  tieGame?: string;
  /** That game is a runtime game, running in the arena now. */
  tieArena?: boolean;
  tieDone?: string;
  minigameStatus?: string;
  // duel
  challengerId?: PlayerId;
  defenderId?: PlayerId;
  pot?: number;
  tax?: number;
  isYieldDuel?: boolean;
  yieldingOpener?: PlayerId;
  isTiebreak?: boolean;
  tiebreakerBids?: Record<PlayerId, number>;
  isGambit?: boolean;
  originalGiftId?: GiftId;
  isReprisal?: boolean;
  reprisalDepth?: number;
  hostPeeked?: true;               // the host looked at the sealed bids (admin_peek_bids; logged)
  duelVotes?: Record<PlayerId, DuelVote>;
  voteEndsAt?: number;             // duel voting window (host clock); see voting.ts
  voteClosed?: boolean;            // host closed voting early
  duelReady?: Record<PlayerId, boolean>;   // the duelists who have said they are ready (duelready.ts)
  duelReadyAt?: number;
  // which duel is played (duelgame.ts)
  duelGame?: DuelGameChoice;
  wheel?: WheelSpin;
  duelAppStartedAt?: number;
  duelGameAt?: number;             // when the picker picked the duel's game
  /** The table is bigger than the duel's game holds: who plays it (roster.ts). Everyone else watches and may back a duelist. */
  duelRoster?: PlayerId[];
  /** That game is played as a series at this table (its `bestOf`): which round is on, and the rounds each duelist has won. */
  duelSeries?: { of: number; toWin: number; round: number; wins?: Record<PlayerId, number> };
  seriesPlayed?: Record<string, string>;
  duelGameWinner?: PlayerId;       // an in-app duel game decided it; the host resolves
  duelGameOutcome?: { status: 'no_contest'; reason: string } | null; // it couldn't decide: the host picks
  /** A duellist would rather not have their drawing sent to an AI company: AI Art Critic is off for this duel (drawoff.ts). */
  drawOffDeclined?: PlayerId;
  arenaHandedOff?: string;         // a runtime mini-game handed its result back (once)
  /** An in-app game's ending has already told every screen this player won and what they take (core/stakes.ts):
   *  if the duel is then settled for them, it is not announced again (`lastDuel.announced`). */
  duelAnnounced?: PlayerId;
  /** A bonus round (core/bonus.ts): a game for Party points alone, between two turns. */
  bonus?: { gameId: string };
  /** A Game Lab game in the lobby (minigames/lab.ts): practice, nothing at stake; how it was set up. */
  lab?: { gameId: string; players: PlayerId[]; mode: string; duelists?: PlayerId[]; draw?: 'phone' | 'paper' };
  // double-tap guards (claimTurn)
  duelStartedBy?: PlayerId;
  resolvedBy?: PlayerId;
  // a classic exchange (core/classic.ts): the steals this turn has had and the gift its chooser may not take back;
  // a duel for a steal, or for the first player's last swap
  classic?: { steals: number; barred?: GiftId };
  isClassicSteal?: boolean;
  isClassicFinal?: boolean;
  // reprisal offer
  reprisalPlayerId?: PlayerId;
  /** Phase `keep_choice`: the loser of a duel already holds a gift (`own`) and is owed the winner's old one (`theirs`,
   *  from `from`): they choose which to keep by `endsAt`; the other goes to the Misfit pile (core/duel.ts keepChoice). */
  keep?: { pid: PlayerId; own: string; theirs: string; from: PlayerId; endsAt: number };
  keepDone?: true;
  excludedGiftId?: GiftId;
  // endgame
  misfitId?: GiftId;
  misfitName?: string;
  isMisfitDuel?: boolean;
  isEndgameSteal?: boolean;
  isEndgameAuction?: boolean;
  isNoBidsDuel?: boolean;
  bidderHadGift?: boolean;
  bidderOldGift?: GiftId | null;
}

export interface LastDuel {
  winnerId: PlayerId;
  loserId: PlayerId;
  pot: number;
  dividend: number;
  loserPaid: number;
  /** The loser was the challenger (not a yield duel, where both were). */
  loserChallenged?: true;
  at: number | ServerTime;
  /** An in-app game's ending announced this result, stakes and all, before it was settled: no verdict after it. */
  announced?: true;
  /** The loser is offered a Reindeer Reprisal next (there is a gift they may go for and chips to pay for it). */
  reprisal?: true;
  /** Spectator bets on this duel: the pool, what each winning chip got back, what went back to the Fund,
   *  how many backed the winner, what waits for the next duel; `returned`: nobody backed the winner. */
  bets?: { pool: number; each: number; toBank: number; winners: number; carry: number; returned?: boolean };
}

export interface Game {
  cup?: import('./minigames/cup').Cup;
  hostId?: string;
  hostUid?: string;
  createdAt?: number;
  phase: GamePhase;
  settings?: Settings;
  players?: Record<PlayerId, Player>;
  gifts?: Record<GiftId, Gift>;
  currentTurn?: Turn | null;
  /** The AI critic has had a key that worked: without one now, it was lost, not left out (the host is asked for it). */
  criticGiven?: boolean | null;
  minigame?: import('./party').PartyGame | import('./drawoff').DrawOff | null;
  lastDuel?: LastDuel | null;
  /** The board between turns: the scores when it was last shown and now (core/standings.ts). */
  standings?: import('./standings').Standings | null;
  /** When the opening word went up on the shared screen (core/standings.ts); null once the host has moved on. */
  intro?: number | null;
  /** The how-to-play film on the shared screen (core/film.ts), and whether this table has seen it. */
  film?: import('./film').Film | null;
  filmSeen?: boolean;
  /** The gifts that last changed hands, and between whom (core/handover.ts). */
  handover?: import('./handover').Handover | null;
  /** New names waiting at the door (core/door.ts). The host sees them all; a phone sees only its own. */
  knocks?: Record<PlayerId, Knock> | null;
  /** How well the bots play, 1 (a beginner) to 5 (an expert); absent = 3 (core/bots.ts). The host sets it. */
  botSkill?: number | null;
  /** The mini-games this table has already played tonight (so only the first go gets a practice round). */
  triedGames?: Record<string, true> | null;
  /** Spectator bets: chips left in the pool by earlier duels, waiting for the next one (scoring.ts). */
  betPool?: number | null;
  /** players + gifts as they were before the last duel was resolved (Admin → Undo); never shown. */
  undo?: Pick<Game, 'players' | 'gifts'> | null;
  /** A runtime mini-game (core/minigames): server only; each screen gets arenaView instead. */
  arena?: import('./minigames/runtime').ArenaInstance | null;
  /** Who has been teammates in a team game, and how often (so the next deal splits them up). */
  teamPairs?: Record<string, number>;
  /** How many mini-games each person has sat out tonight (a game that holds fewer than the table: roster.ts). */
  satOut?: Record<PlayerId, number> | null;
  /** Gifts entered beforehand (core/pledge.ts): what each player is giving; who is dealt whose to open (server only);
   *  each opened gift's photo; and who gave it (nobody sees that until the night has ended). */
  pledges?: Record<PlayerId, import('./pledge').Pledge> | null;
  pledgeFor?: Record<PlayerId, PlayerId> | null;
  giftPhotos?: Record<GiftId, string> | null;
  givers?: Record<GiftId, PlayerId> | null;
  arenaView?: import('./minigames/runtime').ArenaView | null;
  /** The games the host took off the invitation to a game made ahead (core/invite.ts). */
  inviteOff?: string[] | null;
  /** When the host started the game (the room's clock), and the bonus rounds' books (core/bonus.ts). */
  startedAt?: number | ServerTime | null;
  bonus?: import('./bonus').BonusState | null;
  /** The room duels fought so far, in order (`fightGames: 'room'`: none comes up again until all have had a turn). */
  roomPlayed?: string[];
  /** Classic: who was drawn first (the last swap is theirs), and that the last swap has been offered. */
  classicFirst?: PlayerId | null;
  classicSwapped?: boolean | null;
}

/** RTDB server timestamp placeholder ({".sv": "timestamp"} is what serverTimestamp() sends). */
export interface ServerTime { '.sv': 'timestamp' }
export const SERVER_TIME: ServerTime = { '.sv': 'timestamp' };

/** A multi-path update relative to games/{room}: 'players/p1/chips' → 9, 'currentTurn' → null … */
export type Updates = Record<string, unknown>;

export type EventKind = 'gift' | 'bid' | 'duel';
export interface GameEvent { text: string; kind: EventKind }

/** What an action does: one atomic write, log lines for the host, and anything to do next. */
export interface Plan {
  updates: Updates;
  events: GameEvent[];
  /** Follow-ups the host runs after the write lands (they need the new state). */
  then?: 'drawEndgamePlayer' | 'checkEndgameContinue';
  /** Set when the action was refused (not enough chips, wrong phase …). */
  error?: string;
  /**
   * Win this first (a set-if-empty transaction at `path`) or don't apply the plan at all:
   * a double-tap, a second host tab, or a timer racing a button can't apply it twice.
   */
  claim?: { path: string; value: unknown };
}
