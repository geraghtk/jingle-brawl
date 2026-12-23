// Bonus rounds: a mini-game the whole table plays for Party points alone, with no gift and no chips behind it. The
// room adds one between turns when the game is on course to end well short of the length it is aiming for, so a table
// that bids little (and so duels little) still gets its games; and one at least, once half the gifts are open. Only in
// the full game, only between turns of the main
// game after the first gift, never during the Misfit Lottery.
//
//   the aim     settings.gameLength: 'auto' (about 7.5 minutes a player, between 30 and 90), minutes, or 'off'.
//               The host can change it while the game is on (`setBonusLength`: game.bonus.length).
//   the guess   time played so far, plus the gifts still wrapped at the pace of the turns so far (`bonusOutlook`).
//   the round   one of the host's ticked games that the whole table can play: a scored game, or a team game from
//               four players (`bonusGames`). The host can also ask for one now (`queueBonus`).
import { duelApps, startRuntimeGame, whoPlays } from './duelgame';
import type { DuelApp } from './duelgame';
import { styleOf } from './classic';
import { bonusSecs } from './lengths';
import { getDef } from './minigames/registry';
import { arenaOf, payRewards } from './minigames/runtime';
import { GAMES } from './party';
import type { PartyGame, PartyType } from './party';
import { startPartyGame } from './partyflow';
import type { Rng } from './rng';
import { atTable, fairRoster, recordSatOut } from './roster';
import { wrappedGifts } from './rules';
import { config } from './settings';
import { refuse, Tx } from './tx';
import type { Game, Plan, PlayerId } from './types';

/** What the game aims to last: worked out from the table, a number of minutes, or no aim (no bonus rounds). */
export type GameLength = 'auto' | 'off' | number;
/** The aims Setup and the console offer, in minutes. */
export const LENGTH_CHOICES = [45, 60, 90] as const;
/** 'auto': this many minutes a player, within these bounds (8 players: an hour). */
export const AUTO_LENGTH = { perPlayer: 7.5, min: 30, max: 90 } as const;
/** A turn's length before the table has shown its own pace, and how many turns that guess counts as. */
const TYPICAL_TURN_MS = 180_000, PRIOR_TURNS = 2;
/** A round's instructions, Ready and ending, on top of the game's own length. */
const ROUND_OVERHEAD_MS = 45_000;
/** The sketch game needs somebody else's drawings to vote on. */
const MIN_PLAYERS: Partial<Record<string, number>> = { sketch_off: 3 };

export interface BonusState {
  /** The host's aim, set while the game is on (else settings.gameLength). */
  length?: GameLength;
  /** Rounds played, the last one's game (not the same twice running), and the time they have taken in all. */
  count?: number;
  last?: string;
  ms?: number;
  /** How many gifts were open when the last round began: at most one round between two gifts. */
  atOpened?: number;
  /** Turns in a row that ended with no duel (the room would rather fill those). */
  quiet?: number;
  /** The host asked for a round: it starts when the turn is over. With a game: that one. */
  queued?: { on: true; gameId?: string } | null;
  /** When the round now on began; and the claims that keep one from starting twice. */
  beganAt?: number | null;
  started?: Record<string, number>;
}

export const autoMinutes = (players: number) => Math.max(AUTO_LENGTH.min, Math.min(AUTO_LENGTH.max, Math.round(players * AUTO_LENGTH.perPlayer)));
/** Bonus rounds exist in this game at all (the full game only: a classic exchange has none). */
export const bonusGame = (game: Game) => styleOf(game) === 'yuleduel';
/** The aim in force: the host's change, else the setting. */
export const lengthOf = (game: Game): GameLength => game.bonus?.length ?? config(game.settings).gameLength;
export function targetMinutes(game: Game): number | null {
  const l = lengthOf(game);
  return l === 'off' ? null : l === 'auto' ? autoMinutes(Object.keys(game.players || {}).length) : l;
}

/** The ticked games a bonus round can be: scored for the whole table, or a team game (from four players). */
export function bonusGames(game: Game): DuelApp[] {
  const n = atTable(game, []).length;
  return duelApps(game).filter((a) => {
    if (a === 'draw_off' || n < (MIN_PLAYERS[a] ?? 2)) return false;
    if (a in GAMES) return true;
    const def = getDef(a);
    if (!def) return false;
    return whoPlays(a, n) === 'teams' || def.supportedModes.includes('free_for_all');
  });
}
const roundMs = (app: string, players: number) => bonusSecs(app, players) * 1000 + ROUND_OVERHEAD_MS;
/** What a game is told when it is a bonus round: a free-for-all has no duel to settle, so it plays for places and
 *  pays them (without this Pass the Gremlin and Ring Toss paid nobody). Team games pay their winning team anyway. */
export const BONUS_CONFIG: Record<string, Record<string, unknown>> = {
  pass_the_gremlin: { lastStanding: true },
  reindeer_ring_toss: { payTable: true },
};

export interface Outlook {
  /** The aim, in ms (null: none). */
  target: number | null;
  elapsed: number;
  /** When the game looks like ending, counted from its start, at the pace of its turns so far. */
  projected: number;
  /** How far short of the aim that is (negative: running long). */
  gap: number;
}
/** Where the game stands against its aim. Null before it has started (or when it never recorded a start). */
export function bonusOutlook(game: Game, now: number): Outlook | null {
  if (typeof game.startedAt !== 'number' || game.phase !== 'main') return null;
  const elapsed = Math.max(0, now - game.startedAt);
  const opened = Object.keys(game.gifts || {}).length, left = wrappedGifts(game);
  const inTurns = Math.max(0, elapsed - (game.bonus?.ms || 0));          // (time in bonus rounds is not the turns' pace)
  const turn = (inTurns + TYPICAL_TURN_MS * PRIOR_TURNS) / (opened + PRIOR_TURNS);
  const projected = elapsed + left * turn;
  const minutes = targetMinutes(game);
  const target = minutes == null ? null : minutes * 60_000;
  return { target, elapsed, projected, gap: target == null ? 0 : target - projected };
}

/** Between two turns: should the room play a bonus round now, before the next name is drawn? */
export function bonusDue(game: Game, now: number): boolean {
  if (!bonusGame(game) || game.phase !== 'main' || game.currentTurn) return false;
  const opened = Object.keys(game.gifts || {}).length;
  if (!opened) return false;                                             // not before the first gift
  const games = bonusGames(game);
  if (!games.length) return false;
  if (game.bonus?.queued) return true;                                   // the host asked (even after the last gift: it was promised)
  if (!wrappedGifts(game)) return false;                                 // the room adds none once every gift is open
  if ((game.bonus?.atOpened ?? -1) === opened) return false;             // one round between two gifts
  const out = bonusOutlook(game, now);
  if (!out || out.target == null) return false;
  // a game has one at least, by the time half its gifts are open: with the fights in the room, it is where the
  // phones' games are played
  if (!game.bonus?.count && opened * 2 >= opened + wrappedGifts(game)) return true;
  // enough time to fill for the shortest round there is; after a turn that had its duel the room holds off
  // unless it is well behind, or the gifts are nearly all open
  const shortest = Math.min(...games.map((a) => roundMs(a, atTable(game, []).length)));
  const keen = (game.bonus?.quiet || 0) > 0 || wrappedGifts(game) <= 2;
  return out.gap >= shortest * (keen ? 1 : 2);
}

/** Start a bonus round (the room's own step between turns, or the host's "Play a game now" with nothing else on). */
export function startBonus(game: Game, ctx: { now: number; rng: Rng }): Plan {
  if (!bonusGame(game) || game.phase !== 'main') return refuse('No bonus rounds in this game');
  if (game.currentTurn) return refuse('Finish the current turn first');
  const games = bonusGames(game);
  if (!games.length) return refuse('None of the ticked games can be a bonus round');
  const asked = game.bonus?.queued?.gameId;
  const fresh = games.filter((a) => a !== game.bonus?.last);
  const from = fresh.length ? fresh : games;
  const app = asked && games.includes(asked) ? asked : from[Math.floor(ctx.rng() * from.length)];
  const opened = Object.keys(game.gifts || {}).length;
  const tx = new Tx(game).claim(`bonus/started/n${game.bonus?.count || 0}`, ctx.now)
    .set('bonus/queued', null).set('bonus/atOpened', opened).set('bonus/last', app).set('bonus/count', (game.bonus?.count || 0) + 1)
    .set('bonus/beganAt', ctx.now).set('arena', null).set('minigame', null);
  const label = GAMES[app as PartyType]?.label ?? getDef(app)?.label ?? 'a game';
  tx.event(`⭐ Bonus round: ${label}, for Party points only. No gift is at stake.`, 'duel');
  const def = getDef(app);
  if (!def) {
    tx.set('currentTurn', { phase: 'minigame_party', bonus: { gameId: app } });
    startPartyGame(tx, app as PartyType, 'bonus', [], ctx);
    return tx.plan();
  }
  const table = atTable(game, []);
  const roster = fairRoster(game, [], def.maxPlayers) ?? table;
  if (roster.length < table.length) recordSatOut(tx, roster);
  // a team game needs two captains: two of the players, picked by the room
  let pair: [PlayerId, PlayerId] | null = null;
  if (whoPlays(app, table.length) === 'teams') {
    const pool = [...roster];
    const a = pool.splice(Math.floor(ctx.rng() * pool.length), 1)[0], b = pool[Math.floor(ctx.rng() * pool.length)];
    if (!a || !b) return refuse('A team game needs more players');
    pair = [a, b];
  }
  tx.set('currentTurn', { phase: 'minigame_arena', bonus: { gameId: app } });
  let started: { error?: string };
  try { started = startRuntimeGame(tx, game, def, pair, roster, ctx, BONUS_CONFIG[app]); }
  catch (e) { started = { error: (e as Error).message }; }
  if (started.error) return refuse(started.error);
  return tx.plan();
}

/** A bonus round is on. */
export const inBonus = (game: Game) => !!game.currentTurn?.bonus;

/** The round is over (its ending has been on the screens, or the host stopped it): its Party points are paid and
 *  the game goes on with the next name. */
export function bonusOver(game: Game, now: number): Plan {
  const t = game.currentTurn;
  if (!t?.bonus) return refuse('No bonus round');
  const a = arenaOf(game);
  const tx = new Tx(game).claim('currentTurn/arenaHandedOff', a?.instanceId ?? 'bonus');
  if (a?.result && !(a.practice && a.endedAt != null)) payRewards(tx, a);
  closeRound(tx, now);
  return tx.plan();
}
/** The books of a finished round: the time it took comes off the turns' pace. */
export function closeRound(tx: Tx, now: number): void {
  const b: BonusState = tx.game.bonus || {};
  const took = typeof b.beganAt === 'number' ? Math.max(0, now - b.beganAt) : 0;
  tx.set('bonus/ms', (b.ms || 0) + took).set('bonus/beganAt', null).set('arena', null).set('minigame', null).set('currentTurn', null);
}
/** A scored party game's results have had their time: the same ending (partyflow.ts calls this). */
export function partyBonusOver(tx: Tx, _mg: PartyGame, now: number): Tx { closeRound(tx, now); return tx; }

/** The host stops a bonus round: nothing is paid. */
export function cancelBonus(game: Game, now: number): Plan {
  if (!inBonus(game)) return refuse('No bonus round');
  const tx = new Tx(game).claim('currentTurn/arenaHandedOff', 'cancelled');
  closeRound(tx, now);
  return tx.event('⭐ The bonus round was stopped: no points', 'duel').plan();
}

/** The host changes what the game aims for (or switches bonus rounds off) while it is on. */
export function setBonusLength(game: Game, minutes: number): Plan {
  if (!bonusGame(game)) return refuse('No bonus rounds in this game');
  const length: GameLength = minutes < 0 ? 'auto' : minutes === 0 ? 'off' : Math.max(15, Math.min(240, Math.round(minutes)));
  const say = length === 'off' ? 'no more bonus rounds' : length === 'auto' ? `back to automatic (about ${autoMinutes(Object.keys(game.players || {}).length)} minutes)` : `about ${length} minutes`;
  const tx = new Tx(game).set('bonus/length', length).event(`⏱️ The host set the game's length: ${say}`, 'duel');
  if (length === 'off') tx.set('bonus/queued', null);
  return tx.plan();
}

/** The host asks for a bonus round: now if nothing is on, else as soon as the turn is over. */
export function queueBonus(game: Game, gameId: string | undefined, ctx: { now: number; rng: Rng }): Plan {
  if (!bonusGame(game) || game.phase !== 'main') return refuse('A bonus round is for the main game');
  if (inBonus(game)) return refuse('A bonus round is already on');
  if (!wrappedGifts(game)) return refuse('Every gift is open: no more bonus rounds');
  const games = bonusGames(game);
  if (!games.length) return refuse('None of the ticked games can be a bonus round');
  if (gameId && !games.includes(gameId)) return refuse('That game cannot be a bonus round here');
  const queued = { on: true as const, ...(gameId ? { gameId } : {}) };
  if (!game.currentTurn && Object.keys(game.gifts || {}).length) return startBonus({ ...game, bonus: { ...(game.bonus || {}), queued } }, ctx);
  return new Tx(game).set('bonus/queued', queued).event('⭐ The host called a bonus round: it starts when this turn is over', 'duel').plan();
}

/** A turn of the main game is over: with a duel, or with none (the room would rather fill the quiet ones). */
export function noteTurn(tx: Tx, hadDuel: boolean): void {
  if (!bonusGame(tx.game)) return;
  tx.set('bonus/quiet', hadDuel ? 0 : (tx.game.bonus?.quiet || 0) + 1);
}
