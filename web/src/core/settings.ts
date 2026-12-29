import { isCriticId } from './critics';
import { isCriticVoice } from './criticVoice';
import type { DuelApp } from './duelgame';
import { ON_CAMERA_ROOM_GAMES, REMOTE_GAMES, remoteFitness, remoteLabel, roomGameFitness, roomSample } from './minigames/remote';
// House settings: defaults + reading what a game stored.
import type { DividendRule, DuelTableGames, GremlinChallenges, PartyPrize, RoomGameNote, Settings } from './types';

export interface Config {
  /** The day the party is on, for a game made ahead of it (null: made to play now). */
  playOn: number | null;
  /** What the game aims to last; 'off': no bonus rounds (core/bonus.ts). */
  gameLength: import('./bonus').GameLength;
  /** Which game is played (core/classic.ts). */
  style: import('./classic').Style;
  stealLimit: number;
  stealsPerTurn: number;
  finalSwap: boolean;
  publicChips: boolean;
  joinApproval: boolean;
  fullBots: boolean;
  /** The Game Lab lists the prototype games (minigames/registry.ts `previewGames`). The server's own switch, like `fullBots`. */
  previewGames: boolean;
  startingChips: number | null;   // null = variable by table size
  maxReprisalDepth: number;
  maxBid: number;
  maxWinnerPayout: number;
  loserDividend: number;
  loserDividendRule: DividendRule;
  taxThreshold: number;
  baseCost: number;
  partyPrize: PartyPrize;
  spectatorBets: number;
  voteWindow: number;
  duelGames: string[];
  /** The host's notes on their own room duels: how each is won, and whether it works on a call. */
  roomGames: RoomGameNote[];
  duelAppGames: DuelApp[];        // the in-app games the host ticked
  duelAppsGiven: boolean;         // the host chose the list themselves (else: duelTableGames decides)
  duelTableGames: DuelTableGames;
  /** Fights over a gift are room duels only, or anything ticked (duelgame.ts `duelOptions`). A game made without the setting: anything. */
  fightGames: 'room' | 'any';
  criticDraw: 'phone' | 'paper';
  duelPick: 'defender' | 'wheel' | 'off';
  gremlinChallenges: GremlinChallenges;
  /** Before a mini-game: its instructions, and nobody starts until every player has pressed Ready. */
  readyCheck: boolean;
  /** More time in the mini-games (minigames/pace.ts). */
  pace: 'normal' | 'relaxed';
  /** A short practice the first time a mini-game comes up in a night. */
  practiceRound: boolean;
  /** The room draws the next name when a turn is over (the drawn player names their gift on their phone) and ends the
   *  night when everyone has a gift (Kevin, 2026-11-27). Off: the host presses Draw and End Game. */
  autoDraw: boolean;
  /** Gifts are entered in the lobby and unwrapped on screen: a video-call night (core/pledge.ts). */
  giftsAhead: boolean;
  /** The how-to-play film after Start (core/film.ts). Setup sends it on; a room made without the setting plays none. */
  openingFilm: boolean;
}

export const DEFAULT_DUEL_GAMES = ['Rock, Paper, Scissors', 'Thumb War', 'Staring Contest', 'Odds & Evens', 'Arm Wrestle', 'Rhyme Battle'];

export const DEFAULTS: Config = {
  playOn: null,
  gameLength: 'auto',
  style: 'yuleduel',
  stealLimit: 3,
  stealsPerTurn: 3,
  finalSwap: true,
  publicChips: false,
  joinApproval: false,
  fullBots: false,
  previewGames: false,
  startingChips: null,
  maxReprisalDepth: 1,
  maxBid: 4,
  maxWinnerPayout: 2,
  loserDividend: 1,
  loserDividendRule: 'defenders',
  taxThreshold: 2,
  baseCost: 1,
  partyPrize: 'points_chips',
  spectatorBets: 0,
  voteWindow: 30,
  duelGames: DEFAULT_DUEL_GAMES,
  roomGames: [],
  duelAppGames: [],
  duelAppsGiven: false,
  duelTableGames: 'all',
  fightGames: 'any',
  criticDraw: 'phone',
  duelPick: 'defender',
  gremlinChallenges: 'mixed',
  readyCheck: true,
  pace: 'normal',
  practiceRound: true,
  autoDraw: true,
  giftsAhead: false,
  openingFilm: false,
};

/** How far each number may go (the setup screen offers far less; 99 is its "unlimited" / "never"). A
 *  setting from the network is clamped to these: an absurd one once made the room list a billion bids. */
export const LIMITS = {
  startingChips: [1, 99], maxReprisalDepth: [0, 10], maxBid: [0, 99], maxWinnerPayout: [0, 99], taxThreshold: [0, 99],
  baseCost: [0, 99], spectatorBets: [0, 9], voteWindow: [0, 600], stealLimit: [0, 9], stealsPerTurn: [0, 9],
} as const;
type Numeric = keyof typeof LIMITS;
const within = (key: Numeric, v: unknown): number | undefined => {
  if (typeof v !== 'number' || !Number.isFinite(v)) return undefined;
  const [lo, hi] = LIMITS[key];
  return Math.max(lo, Math.min(hi, Math.floor(v)));
};
const oneOf = <T extends string>(v: unknown, of: readonly T[]): T | undefined => of.find((x) => x === v);
const MAX_DUEL_GAMES = 30, MAX_GAME_NAME = 80, MAX_APPS = 20;
/** A host's own room duel (Setup's card): how long its name and its line may be, and how many there may be. */
export const ROOM_GAME_NAME = 40, ROOM_GAME_HOW = 90, MAX_ROOM_NOTES = 12;
const APP_ID = /^[a-z][a-z0-9_]{0,39}$/;   // a game's id: starts with a letter (so never __proto__)

/** A room's settings as given by whoever created it (anyone can): only the settings there are, each of
 *  its own kind and within LIMITS; everything else is dropped. What it returns is what the room stores. */
export function sanitizeSettings(raw: unknown): Settings {
  const r = (raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}) as Record<string, unknown>;
  const out: Settings = {};
  if (typeof r.publicChips === 'boolean') out.publicChips = r.publicChips;
  if (typeof r.joinApproval === 'boolean') out.joinApproval = r.joinApproval;
  for (const k of Object.keys(LIMITS) as Numeric[]) {
    const n = within(k, r[k]);
    if (n !== undefined) out[k] = n;
  }
  if (typeof r.playOn === 'number' && Number.isFinite(r.playOn) && r.playOn > 0) out.playOn = Math.floor(r.playOn);   // (the room server holds it to its own limits: core/ahead.ts)
  if (r.gameLength === 'auto' || r.gameLength === 'off') out.gameLength = r.gameLength;
  else if (typeof r.gameLength === 'number' && Number.isFinite(r.gameLength)) out.gameLength = Math.max(15, Math.min(240, Math.round(r.gameLength)));
  const style = oneOf(r.style, ['yuleduel', 'classic', 'classic_duels'] as const);
  if (style) out.style = style;
  if (typeof r.finalSwap === 'boolean') out.finalSwap = r.finalSwap;
  const rule = oneOf(r.loserDividendRule, ['everyone', 'defenders', 'nobody'] as const);
  if (rule) out.loserDividendRule = rule;
  const fights = oneOf(r.fightGames, ['room', 'any'] as const);
  if (fights) out.fightGames = fights;
  const drawOn = oneOf(r.criticDraw, ['phone', 'paper'] as const);
  if (drawOn) out.criticDraw = drawOn;
  const prize = oneOf(r.partyPrize, ['points_chips', 'points', 'none'] as const);
  if (prize) out.partyPrize = prize;
  const pick = oneOf(r.duelPick, ['defender', 'wheel', 'off'] as const);
  if (pick) out.duelPick = pick;
  const tableGames = oneOf(r.duelTableGames, ['teams', 'all', 'off'] as const);
  if (tableGames) out.duelTableGames = tableGames;
  const grem = oneOf(r.gremlinChallenges, ['mixed', 'quick_math', 'memory_flash', 'perfect_timing'] as const);
  if (grem) out.gremlinChallenges = grem;
  if (typeof r.readyCheck === 'boolean') out.readyCheck = r.readyCheck;
  if (typeof r.practiceRound === 'boolean') out.practiceRound = r.practiceRound;
  if (typeof r.autoDraw === 'boolean') out.autoDraw = r.autoDraw;
  if (typeof r.giftsAhead === 'boolean') out.giftsAhead = r.giftsAhead;
  if (typeof r.openingFilm === 'boolean') out.openingFilm = r.openingFilm;
  const pace = oneOf(r.pace, ['normal', 'relaxed'] as const);
  if (pace) out.pace = pace;
  // one of the listed critics (an unknown id is no critic); the operator's endpoint's description is the server's to
  // write (aiCriticCustom is never copied from a request)
  const critic = r.aiCriticBackend === 'ollama' ? 'ollama' : isCriticId(r.aiCriticBackend) ? r.aiCriticBackend : undefined;
  if (critic) out.aiCriticBackend = critic;
  if (r.criticVoice === 'text' || isCriticVoice(r.criticVoice)) out.criticVoice = r.criticVoice;
  // the host's own duels: text, one per line ("" = none)
  if (typeof r.duelGames === 'string' || Array.isArray(r.duelGames)) {
    const given: unknown[] = typeof r.duelGames === 'string' ? r.duelGames.slice(0, MAX_DUEL_GAMES * (MAX_GAME_NAME + 1)).split('\n') : r.duelGames;
    out.duelGames = given.filter((x): x is string => typeof x === 'string').map((x) => x.trim().slice(0, MAX_GAME_NAME)).filter(Boolean).slice(0, MAX_DUEL_GAMES).join('\n');
  }
  // what the host said of their own room duels: a name, a line, a yes or no (text is drawn as text, never as markup)
  if (Array.isArray(r.roomGames)) {
    const notes: RoomGameNote[] = [];
    for (const x of r.roomGames) {
      const o = (x && typeof x === 'object' && !Array.isArray(x) ? x : {}) as Record<string, unknown>;
      const name = typeof o.name === 'string' ? o.name.trim().slice(0, ROOM_GAME_NAME) : '';
      if (!name || notes.some((n) => n.name.toLowerCase() === name.toLowerCase())) continue;
      const how = typeof o.how === 'string' ? o.how.trim().slice(0, ROOM_GAME_HOW) : '';
      notes.push({ name, ...(how ? { how } : {}), ...(typeof o.call === 'boolean' ? { call: o.call } : {}) });
      if (notes.length >= MAX_ROOM_NOTES) break;
    }
    if (notes.length) out.roomGames = notes;
  }
  if (Array.isArray(r.duelAppGames)) {
    out.duelAppGames = [...new Set(r.duelAppGames.filter((x): x is string => typeof x === 'string' && APP_ID.test(x)).map(nowCalled))].slice(0, MAX_APPS);
  }
  return out;
}

/** The host's notes on their room duels, as stored (a list comes back from storage as a list or as an object). */
export const roomNotes = (s: Settings | undefined): RoomGameNote[] =>
  (s?.roomGames ? Object.values(s.roomGames) : []).filter((n): n is RoomGameNote => !!n && typeof n.name === 'string');
/** How a room duel is won, in one line: the host's own words for it, else Setup's line for a game it offers. */
export function roomGameHow(s: Settings | undefined, name: string): string | undefined {
  const mine = roomNotes(s).find((n) => n.name.trim().toLowerCase() === name.trim().toLowerCase());
  return mine?.how || roomSample(name)?.how;
}

/** A game that has taken another's place: a list ticked before (a saved Setup, a game set up ahead) means the new one. */
const nowCalled = (id: string): string => (id === 'gift_conveyor' ? 'toy_workshop' : id);

/** The challenge kinds a Gremlin game uses. */
export const gremlinKinds = (c: GremlinChallenges): string[] => (c === 'mixed' ? ['quick_math', 'memory_flash', 'perfect_timing'] : [c]);

/** The settings in force for a game (`??`, never `||`: 0 is a real value, e.g. "0 + Naughty"). */
export function config(settings: Settings | undefined): Config {
  const s = settings || {};
  const style = (['classic', 'classic_duels'] as const).find((x) => x === s.style) ?? DEFAULTS.style;
  return {
    style,
    playOn: typeof s.playOn === 'number' && Number.isFinite(s.playOn) && s.playOn > 0 ? s.playOn : null,
    gameLength: s.gameLength === 'off' ? 'off' : typeof s.gameLength === 'number' && Number.isFinite(s.gameLength) ? Math.max(15, Math.min(240, Math.round(s.gameLength))) : DEFAULTS.gameLength,
    stealLimit: within('stealLimit', s.stealLimit) ?? DEFAULTS.stealLimit,
    stealsPerTurn: within('stealsPerTurn', s.stealsPerTurn) ?? DEFAULTS.stealsPerTurn,
    finalSwap: s.finalSwap ?? DEFAULTS.finalSwap,
    publicChips: style === 'yuleduel' ? s.publicChips ?? DEFAULTS.publicChips : false,   // (a classic game has no chips to show)
    joinApproval: s.joinApproval ?? DEFAULTS.joinApproval,
    fullBots: s.fullBots === true,
    previewGames: s.previewGames === true,
    // numbers are read within LIMITS too (a room saved before settings were checked)
    startingChips: within('startingChips', s.startingChips) ?? null,
    maxReprisalDepth: within('maxReprisalDepth', s.maxReprisalDepth) ?? DEFAULTS.maxReprisalDepth,
    maxBid: within('maxBid', s.maxBid) ?? DEFAULTS.maxBid,
    maxWinnerPayout: within('maxWinnerPayout', s.maxWinnerPayout) ?? DEFAULTS.maxWinnerPayout,
    loserDividend: DEFAULTS.loserDividend,
    loserDividendRule: s.loserDividendRule ?? DEFAULTS.loserDividendRule,
    taxThreshold: within('taxThreshold', s.taxThreshold) ?? DEFAULTS.taxThreshold,
    baseCost: within('baseCost', s.baseCost) ?? DEFAULTS.baseCost,
    partyPrize: s.partyPrize ?? DEFAULTS.partyPrize,
    spectatorBets: style === 'yuleduel' ? within('spectatorBets', s.spectatorBets) ?? DEFAULTS.spectatorBets : 0,   // (a classic game has no chips to stake)
    voteWindow: within('voteWindow', s.voteWindow) ?? DEFAULTS.voteWindow,
    // Stored as text, one per line ("" = none); older games / RTDB may hand back an array or object
    duelGames: (typeof s.duelGames === 'string' ? s.duelGames.split('\n') : s.duelGames ? Object.values(s.duelGames) : DEFAULTS.duelGames)
      .map(String).map((x) => x.trim()).filter(Boolean),
    roomGames: roomNotes(s),
    duelAppGames: s.duelAppGames ? [...new Set(Object.values(s.duelAppGames).map(nowCalled))] : DEFAULTS.duelAppGames,
    duelAppsGiven: !!s.duelAppGames,
    duelTableGames: (['teams', 'all', 'off'] as const).find((x) => x === s.duelTableGames) ?? DEFAULTS.duelTableGames,
    fightGames: s.fightGames === 'room' && style === 'yuleduel' ? 'room' : 'any',   // (a classic game has no ties or bonus rounds for the phones' games)
    criticDraw: s.criticDraw === 'paper' ? 'paper' : DEFAULTS.criticDraw,
    duelPick: s.duelPick ?? DEFAULTS.duelPick,
    gremlinChallenges: (['mixed', 'quick_math', 'memory_flash', 'perfect_timing'] as const).find((x) => x === s.gremlinChallenges) ?? DEFAULTS.gremlinChallenges,
    readyCheck: s.readyCheck ?? DEFAULTS.readyCheck,
    pace: s.pace === 'relaxed' ? 'relaxed' : DEFAULTS.pace,
    practiceRound: s.practiceRound ?? DEFAULTS.practiceRound,
    autoDraw: s.autoDraw ?? DEFAULTS.autoDraw,
    giftsAhead: s.giftsAhead ?? DEFAULTS.giftsAhead,
    openingFilm: s.openingFilm ?? DEFAULTS.openingFilm,
  };
}

const andList = (xs: string[]) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);
/** The in-app games that fill an empty list on a call: the 'fine' ones, less AI Art Critic (it needs a critic set up). */
const CALL_APPS = REMOTE_GAMES.filter((g) => g.remote === 'fine' && g.id !== 'draw_off').map((g) => g.id);

/**
 * Setup's "We're playing on a video call": keeps the duels to the ones that work apart and gives everyone more
 * time, and says in plain words what it changed. Only removes what the host chose, never adds, unless what is left
 * would be nothing (a call with every duel taken away would have no duels). Running it twice changes nothing more.
 * Without a ticked list (`duelAppGames` absent) the host has not chosen phone games, so the call's games are given.
 * `ownScreens`: every home has the shared screen open on a screen of its own (it runs live there, on the room's
 * clock), so the games played by watching it are kept; otherwise one person shares it through the call, which
 * shows it late, and those games are taken out.
 */
export function remotePreset(settings: Settings, o: { ownScreens?: boolean } = {}): { settings: Settings; changes: string[] } {
  const cfg = config(settings);
  const out: Settings = { ...settings };
  const changes: string[] = [];

  const ticked = settings.duelAppGames ? cfg.duelAppGames : null;
  const plays = (a: DuelApp) => remoteFitness(a) === 'fine' || (!!o.ownScreens && remoteFitness(a) === 'own-screen');
  const fine = (ticked ?? CALL_APPS).filter(plays);
  const apps = fine.length || !ticked?.length ? fine : CALL_APPS;
  const dropped = (ticked ?? []).filter((a) => !apps.includes(a));
  if (!ticked || dropped.length || apps.some((a) => !ticked.includes(a))) {
    out.duelAppGames = apps;
    if (dropped.length) {
      changes.push(`Games on phones: took out ${andList(dropped.map(remoteLabel))}. They are played by watching the shared screen, and a call shows it late.`);
    }
    const added = apps.filter((a) => !ticked?.includes(a));
    if (added.length) changes.push(`Games on phones: put in ${andList(added.map(remoteLabel))}, all played on the phone.`);
  }

  const kept = o.ownScreens ? apps.filter((a) => remoteFitness(a) === 'own-screen') : [];
  if (kept.length) changes.push(`Games on phones: kept ${andList(kept.map(remoteLabel))}. Every home has its own shared screen, so they play as they do in one room.`);

  const room = cfg.duelGames;
  const onCamera = room.filter((g) => roomGameFitness(g, roomNotes(settings)) !== 'room');
  const noDuels = !onCamera.length && !apps.length;
  const keep = onCamera.length || (!room.length && !noDuels) ? onCamera : ON_CAMERA_ROOM_GAMES;
  if (keep.length !== room.length || keep.some((g, i) => g !== room[i])) {
    out.duelGames = keep.join('\n');
    const gone = room.filter((g) => !keep.includes(g));
    if (gone.length) changes.push(`Duels in the room: took out ${andList(gone)}. They need everyone in the same room.`);
    const added = keep.filter((g) => !room.includes(g));
    if (added.length) changes.push(`Duels in the room: put in ${andList(added)}, which work on camera.`);
  }

  if (!cfg.giftsAhead) {
    out.giftsAhead = true;
    changes.push('Gifts: everyone enters theirs on their phone before the start, and each is unwrapped on screen.');
  }

  if (cfg.pace !== 'relaxed') {
    out.pace = 'relaxed';
    changes.push('Pace: relaxed, so a slow connection never costs anyone a game.');
  }
  return { settings: out, changes };
}

/** Rules: 10 chips for up to 10 players, 12 for larger groups. */
export const variableStartingChips = (playerCount: number) => (playerCount <= 10 ? 10 : 12);

/** Minimum Cost for Gambits, Reprisals and Endgame Steals. */
export const minCost = (cfg: Config, naughtyLevel: number) => cfg.baseCost + (naughtyLevel || 0);
