// The Game Lab: try any registered mini-game from the lobby, on the real phones and TV, with
// nothing at stake. No gift, no bids, no duel, no chips or Party points: the host picks the game,
// who plays, the mode and (where the mode has them) the two duelists or captains. The game runs
// on the same runtime as in a duel; the result stays on every screen until the host plays again
// or goes back to the lobby. The real game can't start while a lab game is on.
import { isDrawOff, startDrawOff } from '../drawoff';
import { GAMES } from '../party';
import type { PartyGame, PartyType } from '../party';
import { startPartyGame } from '../partyflow';
import type { Rng } from '../rng';
import { config, gremlinKinds } from '../settings';
import { refuse, Tx } from '../tx';
import type { Game, Plan, PlayerId } from '../types';
import type { GameDefinition, MatchMode } from './contracts';
import { assignTeams } from './engines/teams';
import { pacedConfig } from './pace';
import { getDef, previewGames, registered } from './registry';
import { arenaOf, startArena } from './runtime';

export interface LabSetup { gameId: string; players: PlayerId[]; mode?: MatchMode; duelists?: PlayerId[]; draw?: 'phone' | 'paper' }

/** The test of AI Art Critic: two artists, the room's own critic and voice, no duel. The host's Game Lab only: it needs
 *  a key, so it is not among `labGames` (public practice, the Cup). */
export const CRITIC_TEST = 'draw_off';

/** Modes that name two duelists (or captains). */
export const NEEDS_DUELISTS: MatchMode[] = ['direct_duel', 'party_with_duelists', 'captain_teams'];

/** The modes a game can be tried in with `n` players. */
export function labModes(def: GameDefinition, n: number): MatchMode[] {
  return def.supportedModes.filter((m) => {
    if (m === 'direct_duel') return n === 2;
    if (m === 'party_with_duelists') return n >= 3;
    if (m === 'captain_teams') return n >= 2;
    return n >= 1;   // free_for_all, cooperative: one player can practise alone
  });
}

/** The mode a game is played in for real with `n` players (the lab's default). Two players at a game that is both
 *  a duel and a team game (North Pole Snowboard Cross) get the duel: teams of one are the duel with more waiting. */
export function defaultLabMode(def: GameDefinition, n: number): MatchMode | undefined {
  const modes = labModes(def, n);
  if (n === 2 && modes.includes('direct_duel')) return 'direct_duel';
  for (const m of ['captain_teams', 'direct_duel', 'party_with_duelists', 'free_for_all', 'cooperative'] as MatchMode[]) if (modes.includes(m)) return m;
  return undefined;
}

export const inLab = (game: Game) => !!game.currentTurn?.lab;

/** The party games (Sketch-Off, Whack-an-Elf: the older `game.minigame` kind) can be tried too: everyone picked plays. */
export const isPartyGame = (id: string): id is PartyType => Object.prototype.hasOwnProperty.call(GAMES, id);
const PARTY_MIN: Record<PartyType, number> = { whack_elf: 1, sketch_off: 3 };   // a vote needs somebody else's drawings to choose between

/** May this room's Game Lab offer the prototype games (the server's own switch: settings `previewGames`)? */
export const previewsOn = (game: Pick<Game, 'settings'>): boolean => config(game.settings).previewGames;

/** Everything the lab can start, for its picker. With `previews` (the room's `previewsOn`): the prototypes too, marked. */
export function labGames(previews = false): { id: string; label: string; emoji: string; rules: string; party: boolean; preview?: true }[] {
  return [
    ...registered().map((d) => ({ id: d.id, label: d.label, emoji: d.emoji, rules: d.rules, party: false })),
    ...(Object.keys(GAMES) as PartyType[]).map((id) => ({ id, label: GAMES[id].label, emoji: GAMES[id].emoji, rules: GAMES[id].rules, party: true })),
    ...(previews ? previewGames().map((d) => ({ id: d.id, label: d.label, emoji: d.emoji, rules: d.rules, party: false, preview: true as const })) : []),
  ];
}
/** Seats for a public bot match: two teams of two, three drawings for a vote, or a pair. */
export function practiceSeats(id: string): number {
  if (isPartyGame(id)) return Math.max(2, PARTY_MIN[id]);
  const def = getDef(id);
  if (!def || def.preview) return 0;
  return def.supportedModes.includes('direct_duel') ? 2 : 4;
}

/** Can this party game be tried with `n` players? */
export const partyFits = (id: PartyType, n: number) => n >= PARTY_MIN[id];

/** A lab game is on (running or paused): its result isn't in yet. */
export function labRunning(game: Game): boolean {
  if (!inLab(game)) return false;
  const a = arenaOf(game);
  const mg = game.minigame as PartyGame | undefined;
  if (isDrawOff(game.minigame)) return game.minigame.phase !== 'results';
  return (!!a && (a.lifecycle === 'active' || a.lifecycle === 'paused')) || (!!mg && mg.type in GAMES && mg.phase !== 'results');
}

/** Start (or start again) a lab game. Only in the lobby, and not over one that's still going. */
export function startLab(game: Game, setup: LabSetup, ctx: { now: number; rng: Rng }): Plan {
  if (game.phase !== 'lobby') return refuse('The Game Lab is open in the lobby only');
  if (game.currentTurn && !inLab(game)) return refuse('Something else is going on');
  if (labRunning(game)) return refuse('A game is still running: stop it first');
  const players = [...new Set(setup.players)].filter((id) => game.players?.[id]);
  if (setup.gameId === CRITIC_TEST) {
    const d = setup.duelists?.length ? setup.duelists : players.slice(0, 2);
    if (players.length !== setup.players.length || d.length !== 2 || d[0] === d[1] || !d.every((id) => players.includes(id))) return refuse('Pick two different players to draw');
    const draw = (setup.draw ?? config(game.settings).criticDraw) === 'paper' && d.some((id) => !game.players?.[id]?.isBot) ? 'paper' : 'phone';
    const tx = new Tx(game).set('arena', null).set('minigame', null)
      .set('currentTurn', { phase: 'minigame_draw_off', lab: { gameId: CRITIC_TEST, players, mode: 'direct_duel', duelists: d, draw } });
    startDrawOff(tx, [d[0], d[1]], ctx, draw === 'paper');
    return tx.event('🧪 Game Lab: practice, nothing is won or lost', 'duel').plan();
  }
  if (isPartyGame(setup.gameId)) {
    const type = setup.gameId, g = GAMES[type];
    if (players.length !== setup.players.length || !players.length) return refuse('Pick players who are in the room');
    if (!partyFits(type, players.length)) return refuse(`${g.label} needs at least ${PARTY_MIN[type]} players`);
    const tx = new Tx(game).set('arena', null).set('minigame', null).set('currentTurn', { phase: 'minigame_party', lab: { gameId: type, players, mode: 'free_for_all' } });
    startPartyGame(tx, type, 'lab', [], ctx, players);
    return tx.event(`🧪 Game Lab: practice, nothing is won or lost`, 'duel').plan();
  }
  const def = getDef(setup.gameId);
  // a prototype exists only where the server says so: anywhere else it is as if there were no such game
  if (!def || (def.preview && !previewsOn(game))) return refuse('No such game');
  if (players.length !== setup.players.length || !players.length) return refuse('Pick players who are in the room');
  const mode = setup.mode ?? defaultLabMode(def, players.length);
  if (!mode || !labModes(def, players.length).includes(mode)) return refuse(`${def.label} can't be played like that with ${players.length} ${players.length === 1 ? 'player' : 'players'}`);
  let duelists: [PlayerId, PlayerId] | undefined;
  if (NEEDS_DUELISTS.includes(mode)) {
    const d = setup.duelists?.length ? setup.duelists : players.slice(0, 2);
    if (d.length !== 2 || d[0] === d[1] || !d.every((id) => players.includes(id))) return refuse('Pick two different players to duel (or captain)');
    duelists = [d[0], d[1]];
  }
  const participants = mode === 'direct_duel' ? duelists! : players;
  let cfg: unknown;
  if (def.id === 'pass_the_gremlin') cfg = { challenges: gremlinKinds(config(game.settings).gremlinChallenges) };
  if (mode === 'captain_teams') cfg = { teams: assignTeams(duelists!, players, ctx.rng, { pairs: {} }) };   // the lab doesn't remember teammates

  const tx = new Tx(game).set('arena', null).set('minigame', null)
    .set('currentTurn', { phase: 'minigame_arena', lab: { gameId: def.id, players, mode, ...(duelists ? { duelists } : {}) } });
  let started: { error?: string };
  try { started = startArena(tx, def.id, { mode, participants, duelists, config: pacedConfig(game.settings, def.id, cfg), briefing: config(game.settings).readyCheck }, ctx); }
  catch (e) { started = { error: `${def.label} couldn't start: ${(e as Error).message}` }; }
  if (started.error) return refuse(started.error);
  return tx.event(`🧪 Game Lab: practice, nothing is won or lost`, 'duel').plan();
}

/** Back to the lobby (stops a game that's still on). */
export function endLab(game: Game): Plan {
  if (!inLab(game)) return refuse('No Game Lab game');
  return new Tx(game).set('arena', null).set('minigame', null).set('currentTurn', null).event('🧪 Back to the lobby', 'duel').plan();
}
