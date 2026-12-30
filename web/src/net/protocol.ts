// The wire between the room server and the screens (one WebSocket per screen). The server is the
// referee: screens send intents, the server sends each screen its own view of the game.
import type { Intent } from '../core/intents';
import type { FilmReport } from '../core/film';
import type { GameEvent, Game, PlayerId } from '../core/types';

export const PROTOCOL = 2;
/** What every screen on a room its host deleted is told (a fatal error: phones and the console forget the seat). */
export const ROOM_DELETED = 'This room was deleted by its host. Thanks for playing!';
/** Said to every screen still open on a room when the server deletes it for its age (server/src/room/rooms.ts `purge`). */
export const ROOM_EXPIRED = 'This room has closed and its game has been deleted. Thanks for playing!';
export type ViewerKind = 'host' | 'tv' | 'phone';

/** Screen → server. */
export type ClientMsg =
  | { t: 'hello'; v: number; room: string; token?: string }          // no token = the TV
  | { t: 'intent'; id: string; intent: Intent }                      // id: unique per press (resends reuse it)
  | { t: 'ping'; c: number }                                         // c: the screen's clock
  | { t: 'critic_key'; key: string | null }                          // host only: AI Art Critic's key (null = forget it)
  | { t: 'voice_key'; key: string | null }                           // host only: the ElevenLabs key that reads the review out
  | { t: 'seat'; pid: PlayerId }                                     // host only: a fresh link for a player whose phone died
  | { t: 'film'; what: FilmReport }                                  // a shared screen only: the how-to-play film is running here, or over (core/film.ts)
  | { t: 'delete_room' };                                            // host only: delete the room and everything in it now

/** Server → screen. */
export type ServerMsg =
  | { t: 'welcome'; viewer: ViewerKind; pid?: PlayerId }
  | { t: 'state'; version: number; game: Game; now: number }          // this screen's whole view (on connecting)
  | { t: 'patch'; base: number; version: number; updates: Record<string, unknown>; now: number } // what changed in it since `base`
  | { t: 'ack'; id: string; ok: boolean; error?: string }
  | { t: 'log'; events: (GameEvent & { at: number })[] }             // the host console's event log
  | { t: 'pong'; c: number; s: number }                              // s: the server's clock
  | { t: 'error'; error: string; fatal?: boolean }
  | { t: 'critic'; ready: boolean; backend?: string; server?: true; error?: string } // host only: can AI Art Critic be judged? (server: with this server's own key, not the host's)
  | { t: 'voice'; ready: boolean; given: boolean; error?: string }    // host only: can the review be read out? (given: the room holds a key)
  | { t: 'seat'; pid: PlayerId; token: string };                     // host only: that player's token, for a new phone

/** HTTP: create a room (the host), check one, join one (a phone). */
export interface CreateRoomRes { code: string; token: string }
/** `playOn`: the day a game made ahead is waiting for. */
/** `invite`: for a game made ahead, what the invitation shows before a guest has a seat (core/invite.ts). */
export interface LobbyRes { cup?: boolean; exists: boolean; phase?: Game['phase']; names?: string[]; avatars?: string[]; playOn?: number; invite?: import('../core/invite').InviteView }
/** A name already seated in the lobby is asked about first (`JoinTaken`). `again`: that is me, on another device:
 *  I ask the host for that seat back. `another`: I am somebody else with the same name. */
export interface JoinReq { name: string; age?: number | null; avatar?: string | null; again?: boolean; another?: boolean }
/** The answer to a join under a name already seated in the lobby: nothing has happened yet. */
export interface JoinTaken { taken: true; error: string }
/** `waiting`: the door is shut, and this phone waits for the host to let it in (core/door.ts). */
export interface JoinRes { pid: PlayerId; token: string; waiting?: boolean }
