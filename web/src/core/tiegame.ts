// What settles a tied top bid. The host ticks one list of phone games for the night (Setup); a duel is picked from
// it, and so is a tie's game: one that fits how many are tied. A scored game the whole table plays can rank any
// number of tied bidders; a team game or a two-player game can only settle a tie of two, with the tied pair as its
// two sides. AI Art Critic never settles a tie (it asks for consent and spends the host's key). Nothing ticked
// fits: Whack-an-Elf. The duel that follows does not come up as the same game (duelgame.ts: duelOptions).
import { bonusOver } from './bonus';
import { duelApps, startRuntimeGame, afterArena, TEAM_TABLE } from './duelgame';
import type { DuelApp } from './duelgame';
import { getDef } from './minigames/registry';
import { arenaOf, payRewards } from './minigames/runtime';
import { GAMES, rank, tieWinners } from './party';
import type { PartyType } from './party';
import { startPartyGame, tieSettled } from './partyflow';
import type { Rng } from './rng';
import { atTable, fairRoster, recordSatOut } from './roster';
import { nameOf } from './names';
import { Tx } from './tx';
import type { Game, Plan, PlayerId } from './types';

export type TieGoal = 'pick_one' | 'pick_two';
/** The game a tie falls back on: the whole table plays it, any number can be ranked, it needs nothing set up. */
export const TIE_FALLBACK: PartyType = 'whack_elf';

/** Can `app` settle a tie between `tied` people at a table of `players`? (`pick_two`: the two best go on to duel.) */
export function settlesTie(app: DuelApp, tied: number, goal: TieGoal, players: number): boolean {
  if (app === 'draw_off') return false;
  if (app in GAMES) return true;                                   // scored, whole table: any number
  const def = getDef(app);
  if (!def) return false;
  if (def.ranksAll && def.supportedModes.includes('free_for_all')) return true;
  if (tied !== 2 || goal !== 'pick_one') return false;             // from here on: two sides, one winner
  if (def.supportedModes.includes('captain_teams') && (players >= TEAM_TABLE || !def.supportedModes.includes('direct_duel'))) return players >= TEAM_TABLE;
  return def.supportedModes.includes('direct_duel') || def.supportedModes.includes('party_with_duelists');
}

/** The games a tie between these people could be settled by, from the ones the host ticked. */
export function tieGames(game: Game, tied: PlayerId[], goal: TieGoal): DuelApp[] {
  const players = Object.keys(game.players || {}).length;
  return duelApps(game).filter((a) => settlesTie(a, tied.length, goal, players));
}

/** The game for this tie: one of them at random, or the fallback. */
export function tieGameFor(game: Game, tied: PlayerId[], goal: TieGoal, r: Rng): DuelApp {
  const fit = tieGames(game, tied, goal);
  return fit.length ? fit[Math.floor(r() * fit.length)] : TIE_FALLBACK;
}

/** Start the tie's game inside the caller's transaction (the turn already says who is tied and what for). */
export function startTieGame(tx: Tx, goal: TieGoal, tied: PlayerId[], ctx: { now: number; rng: Rng }): void {
  const game = tx.game;
  const app = tieGameFor(game, tied, goal, ctx.rng);
  tx.set('currentTurn/tieGame', app);
  const def = getDef(app);
  if (!def) { startPartyGame(tx, app as PartyType, goal, tied, ctx); return; }
  const roster = fairRoster(game, tied, def.maxPlayers);
  if (roster) recordSatOut(tx, roster);
  const pair = tied.length === 2 && goal === 'pick_one' ? [tied[0], tied[1]] as [PlayerId, PlayerId] : null;
  const started = startRuntimeGame(tx, game, def, pair, roster ?? atTable(game, tied), ctx);
  if (started.error) { tx.set('arena', null).set('currentTurn/tieGame', TIE_FALLBACK); startPartyGame(tx, TIE_FALLBACK, goal, tied, ctx); return; }
  tx.set('currentTurn/tieArena', true);
}

/** Who a finished tie game sends on: the pair's winner, or the best-placed tied bidders of a game everyone was
 *  scored in (level scores split by a steady coin). Empty: the game could not say. */
export function tieArenaWinners(game: Game): PlayerId[] {
  const a = arenaOf(game), t = game.currentTurn;
  const tied = t?.tiedBidders || [];
  if (!a?.result || !t?.tieArena || a.result.status !== 'resolved') return [];
  const goal = t.minigameGoal || 'pick_one';
  if (a.duelists) {
    const w = a.result.duel?.winningDuelistId;
    return w && tied.includes(w) ? [w] : [];
  }
  const scoreOf: Record<PlayerId, number> = {};
  for (const p of a.result.performance || []) if (p.score != null) scoreOf[p.playerId] = p.score;
  if (!tied.some((id) => scoreOf[id] != null)) return [];
  let seed = 7;
  for (let i = 0; i < a.instanceId.length; i++) seed = (Math.imul(seed, 31) + a.instanceId.charCodeAt(i)) | 0;
  return tieWinners(rank(a.participants, scoreOf, seed >>> 0 || 1), tied, goal);
}

/** A finished mini-game's ending has been on the screens. A tie's game sends its winner on to the duel (or, when
 *  it could not decide, the table plays the fallback); anything else is the duel's own (duelgame.ts: afterArena). */
export function arenaOver(game: Game, ctx: { now: number; rng: Rng }): Plan {
  const a = arenaOf(game), t = game.currentTurn;
  if (t?.bonus) return bonusOver(game, ctx.now);   // a bonus round: its points are paid and the game goes on
  if (!a?.result || !t?.tieArena || t.phase !== 'minigame_arena' || (a.practice && a.endedAt != null)) return afterArena(game, ctx);
  const goal = t.minigameGoal || 'pick_one', tied = t.tiedBidders || [];
  const tx = new Tx(game).claim('currentTurn/tieDone', a.instanceId).set('arena', null).set('currentTurn/tieArena', null);
  const winners = tieArenaWinners(game);
  if (winners.length < (goal === 'pick_two' ? 2 : 1)) {
    tx.set('currentTurn/tieGame', TIE_FALLBACK).event(`The tie is still a tie: ${GAMES[TIE_FALLBACK].label} settles it`, 'duel');
    startPartyGame(tx, TIE_FALLBACK, goal, tied, ctx);
    return tx.plan();
  }
  payRewards(tx, a);
  tx.event(`${winners.map((id) => nameOf(game, id, 'Someone')).join(' & ')} win${winners.length > 1 ? '' : 's'} the tie!`, 'bid');
  tieSettled(tx, winners, goal);
  return tx.plan();
}

/** What a screen is told about a tie's game in the arena (added to the view by the projection). */
export interface TieView { goal: TieGoal; tied: PlayerId[]; openerId?: PlayerId; winners: PlayerId[] }
export function tieView(game: Game): TieView | null {
  const t = game.currentTurn;
  if (!t?.tieArena || t.phase !== 'minigame_arena') return null;
  return { goal: t.minigameGoal || 'pick_one', tied: t.tiedBidders || [], ...(t.openerId ? { openerId: t.openerId } : {}), winners: tieArenaWinners(game) };
}
