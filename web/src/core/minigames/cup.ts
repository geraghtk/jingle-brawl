import type { Game, Plan } from '../types';
import type { PartyGame } from '../party';
import { GAMES } from '../party';
import type { Rng } from '../rng';
import { Tx, refuse } from '../tx';
import { defaultLabMode, isPartyGame, labGames, partyFits, startLab } from './lab';
import { getDef } from './registry';
import { arenaOf } from './runtime';

export interface Cup {
  phase: 'lobby' | 'playing' | 'standings' | 'finished';
  host?: string;
  lineup?: string[];
  players?: string[];
  round: number;
  scores?: Record<string, number>;
}

export const CUP_SIZE = 8;
/** How many rounds a cup may have: the host chooses (three unless they say otherwise). */
export const CUP_ROUNDS = { min: 1, max: 8, usual: 3 } as const;
export const humans = (g: Game) => Object.keys(g.players || {}).filter(id => !g.players![id].isBot);
/** Who plays the cup: the people who have joined, never a bot (a cup is for a group; one person alone has Try a Duel). */
export function cupRoster(g: Game) {
  return humans(g); // An accepted seat belongs to the cup even while its socket reconnects.
}
export function cupGames(n: number) {
  return labGames().filter(({ id }) => {
    if (isPartyGame(id)) return partyFits(id, n) && n <= (GAMES[id].maxPlayers ?? CUP_SIZE);
    const def = getDef(id)!;
    return n <= (def.maxPlayers ?? CUP_SIZE) && !!defaultLabMode(def, n);
  });
}

export function openCup(g: Game, host?: string): Plan {
  if (!g.settings?.practiceOnly || g.cup) return refuse('This room cannot open a cup');
  const arena = arenaOf(g);
  if (g.currentTurn && !(arena?.result || (g.minigame as PartyGame)?.phase === 'results')) return refuse('Finish the duel first');
  return new Tx(g).set('currentTurn', null).set('arena', null).set('minigame', null)
    .set('cup', { phase: 'lobby', round: 0, ...(host ? { host } : {}) }).plan();
}

export function playCup(g: Game, round: number, picks: string[] | undefined, ctx: { now: number; rng: Rng }): Plan {
  const cup = g.cup;
  if (!cup || round !== cup.round || !['lobby', 'standings'].includes(cup.phase)) return refuse('This round has already moved on');
  const lineup = cup.lineup ?? picks;
  const players = cup.players ?? cupRoster(g);
  if (players.length < 2) return refuse('A cup needs at least two players');
  if (!lineup || lineup.length < CUP_ROUNDS.min || lineup.length > CUP_ROUNDS.max || !lineup.every(id => cupGames(players.length).some(d => d.id === id))) return refuse(`Choose ${CUP_ROUNDS.min} to ${CUP_ROUNDS.max} games that fit the players here`);
  const gameId = lineup[round];
  const mode = players.length > 2 && getDef(gameId)?.supportedModes.includes('free_for_all') ? 'free_for_all' : undefined;
  const plan = startLab(g, { gameId, players, mode }, ctx);
  if (!plan.error) plan.updates.cup = { ...cup, players, lineup, phase: 'playing', round: round + 1 };
  return plan;
}

export function cupRoundOver(g: Game) {
  const status = arenaOf(g)?.lifecycle;
  return g.cup?.phase === 'playing' && (status === 'completed' || status === 'cancelled' || (g.minigame as PartyGame)?.phase === 'results');
}

export function scoreCup(g: Game): Plan {
  if (!cupRoundOver(g)) return refuse('This round has no result yet');
  const cup = g.cup!;
  const scores = { ...cup.scores };
  const arena = arenaOf(g)?.result;
  const party = (g.minigame as PartyGame)?.results;
  for (const id of cup.players!) {
    let rank: number | undefined;
    if (party) {
      const score = party.scoreOf?.[id] ?? 0;
      rank = 1 + cup.players!.filter(p => (party.scoreOf?.[p] ?? 0) > score).length;
    } else if (arena?.status === 'resolved') {
      const winning = arena.winners?.includes(id);
      const placing = arena.placements?.find(p => p.playerId === id)?.rank;
      const survived = arena.mode === 'free_for_all' && !arena.winners?.length && arena.losers?.length && !arena.losers.includes(id);
      if (arena.mode === 'captain_teams' || arena.mode === 'direct_duel') rank = winning ? 1 : 2;
      else if (placing) rank = placing;
      else if (winning || survived) rank = 1;
      else rank = 1 + (arena.winners?.length || cup.players!.length - (arena.losers?.length ?? 0));
    }
    scores[id] = (scores[id] ?? 0) + (rank ? Math.max(0, 4 - rank) : 0);
  }
  return new Tx(g).set('cup', { ...cup, scores, phase: cup.round === cup.lineup!.length ? 'finished' : 'standings' })
    .set('arena', null).set('minigame', null).set('currentTurn', null).plan();
}
