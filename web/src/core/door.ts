// The door. In the lobby anyone with the code walks in, unless the host chose "Ask me before anyone joins". Once
// the night has started the door is shut: a new name waits ("knocks") until the host lets them in or turns them
// away. Someone who is already at the table is never asked again: their phone has its seat.
import { cleanName, joinPlayer } from './actions';
import { nameOf } from './names';
import { config } from './settings';
import { refuse, Tx } from './tx';
import type { Game, Knock, Plan, PlayerId } from './types';

/** The most people who can wait at once: a stranger with the code cannot fill the host's screen. */
export const MAX_KNOCKS = 8;

/** Does a new name have to wait for the host? */
export const doorShut = (game: Game) => game.phase !== 'lobby' || config(game.settings).joinApproval;

export const knocksOf = (game: Game): [PlayerId, Knock][] =>
  Object.entries(game.knocks || {}).sort(([, a], [, b]) => (a.at || 0) - (b.at || 0));

/** A new name asks to come in. */
/** The player already in the lobby under this name, if there is exactly one and they are a person (the seat a
 *  returning guest on another device would be asking for). Only before the start: once the game is on, a seat holds
 *  a gift and a score, and is not handed over. */
export function seatNamed(game: Game, name: string): PlayerId | null {
  if (game.phase !== 'lobby') return null;
  const want = cleanName(name).toLowerCase();
  const found = Object.entries(game.players || {}).filter(([, p]) => !p.isBot && p.name.trim().toLowerCase() === want);
  return want && found.length === 1 ? found[0][0] : null;
}

export function knock(game: Game, p: { playerId: PlayerId; name: string; now: number; age?: number | null; avatar?: string | null; claims?: PlayerId | null }): Plan {
  const name = cleanName(p.name);
  if (!name) return refuse('Please enter your name');
  if (game.phase === 'ended') return refuse('This game is over.');
  if (knocksOf(game).length >= MAX_KNOCKS) return refuse('The host has a queue at the door. Try again in a moment.');
  const k: Knock = { name, at: p.now, ...(typeof p.age === 'number' ? { age: p.age } : {}), ...(p.avatar ? { avatar: p.avatar } : {}),
    ...(p.claims && game.phase === 'lobby' && game.players?.[p.claims] ? { claims: p.claims } : {}) };
  return new Tx(game).set(`knocks/${p.playerId}`, k).plan();
}

/** The host lets them in: they take a seat exactly as if they had walked in. */
export function admit(game: Game, pid: PlayerId, now: number): Plan {
  const k = game.knocks?.[pid];
  if (!k) return refuse('Nobody by that name is waiting');
  // they are a player who came back on another device: the seat (its name, its face, the gift it entered) moves to
  // this one, and the old device is a stranger from now on. Only in the lobby; if the seat has gone, they walk in anew
  const old = k.claims && game.phase === 'lobby' ? game.players?.[k.claims] : undefined;
  if (old && k.claims) {
    const tx = new Tx(game).set(`players/${pid}`, { ...old, connected: false }).set(`players/${k.claims}`, null).set(`knocks/${pid}`, null);
    if (game.pledges?.[k.claims]) tx.set(`pledges/${pid}`, game.pledges[k.claims]).set(`pledges/${k.claims}`, null);
    if (game.cup?.host === k.claims) tx.set('cup/host', pid);
    return tx.event(`🚪 The host let ${old.name} back in on another device`, 'gift').plan();
  }
  const joined = joinPlayer(game, { playerId: pid, name: k.name, uid: null, now, age: k.age ?? null, avatar: k.avatar ?? null });
  if (joined.error) return joined;
  const tx = new Tx(game);
  for (const [path, v] of Object.entries(joined.updates)) tx.set(path, v);
  return tx.set(`knocks/${pid}`, null).event(`🚪 The host let ${k.name} in`, 'gift').plan();
}

/** The host turns them away: their phone is told, and its seat request is gone. */
export function turnAway(game: Game, pid: PlayerId): Plan {
  if (!game.knocks?.[pid]) return refuse('Nobody by that name is waiting');
  return new Tx(game).set(`knocks/${pid}`, null).plan();
}

/** For a line on the console: who is waiting. */
export const knockName = (game: Game, pid: PlayerId) => game.knocks?.[pid]?.name || nameOf(game, pid, 'Someone');
