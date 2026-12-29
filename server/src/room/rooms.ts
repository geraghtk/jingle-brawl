// Every room on this server: made on demand, loaded from the store after a restart, and the
// token secret they share.
import { criticIdOf, criticInfo } from '../../../web/src/core/critics';
import { checkKeyWith } from '../critic/critic';
import type { KeyCheck } from '../critic/critic';
import { checkSpeaker } from '../critic/voice';
import { isCriticVoice } from '../../../web/src/core/criticVoice';
import { randomInt } from 'node:crypto';
import { sanitizeSettings } from '../../../web/src/core/settings';
import { keptForItsDay, withHeldDay } from '../../../web/src/core/ahead';
import type { Settings } from '../../../web/src/core/types';
import { ROOM_DELETED, ROOM_EXPIRED } from '../../../web/src/net/protocol';
import { newSecret, sign } from '../auth/tokens';
import type { Claims } from '../auth/tokens';
import type { Store } from '../store/store';
import { newCode } from '../../../web/src/core/roomcode';
import { RoomActor } from './actor';
import type { Clock, CriticSource } from './actor';

export const RECOVER_WITHIN_MS = 24 * 60 * 60 * 1000;
export const MAX_LIVE_ROOMS = 2000;
/** How long rooms are kept: deleted after a day untouched, or two hours after the game ended. */
export const KEEP_IDLE_MS = 24 * 60 * 60 * 1000;
export const KEEP_ENDED_MS = 2 * 60 * 60 * 1000;

/** Thrown by `create` when the server already holds as many live rooms as it should. */
export class ServerFull extends Error {
  constructor() { super('The server is full right now. Please try again in a few minutes.'); }
}

/** How long a room that has gone still says why to a screen arriving late. */
export const GOODBYE_MS = 10 * 60_000;

export class Rooms {
  private live = new Map<string, RoomActor>();
  /** Rooms that have just gone, and the words their screens were told: a screen that was between connections at
   *  that moment comes back to the same goodbye, not to "no such room". Memory only, and only for a while. */
  private gone = new Map<string, { words: string; until: number }>();
  readonly secret: string;

  readonly maxLive: number;

  constructor(readonly store: Store, readonly clock: Clock, opts: { secret?: string; seed?: () => number; critics?: CriticSource; maxLive?: number; fullBots?: boolean; previewGames?: boolean; localCritic?: boolean } = {}) {
    this.localCritic = opts.localCritic !== false;
    this.maxLive = opts.maxLive ?? MAX_LIVE_ROOMS;
    this.secret = opts.secret || store.meta('token_secret') || (() => { const s = newSecret(); store.setMeta('token_secret', s); return s; })();
    this.seedFn = opts.seed;
    this.fullBots = !!opts.fullBots;
    this.previewGames = !!opts.previewGames;
    this.critics = opts.critics;
  }
  private seedFn?: () => number;
  /** Rooms made here may be judged by the local critic on this machine. Off on a public server (behind a proxy): there is no such PC, so a room that asks for it gets no critic and the host judges. */
  readonly localCritic: boolean;
  /** Rooms made here keep their bots for the whole night (the operator's switch: `JB_FULL_BOTS=1`, or the debug API). */
  readonly fullBots: boolean;
  /** Rooms made here list the prototype games in the Game Lab (the operator's switch: `JB_PREVIEW_GAMES=1`, or the debug API). */
  readonly previewGames: boolean;
  private critics?: CriticSource;

  /** What Setup may offer beyond the fixed critics (the operator's own endpoint), for `/api/info`. */
  criticOffer(): { custom?: import('../../../web/src/core/critics').CustomCritic } {
    return this.critics?.offer?.() ?? {};
  }

  /** Setup checks a key as it is typed, before there is a room: only a provider that takes a key, at its fixed address. */
  async checkCriticKey(provider: unknown, key: unknown): Promise<KeyCheck> {
    const id = typeof provider === 'string' ? criticIdOf(provider) : null;
    if (!id || !criticInfo(id).takesKey || !this.critics || typeof key !== 'string') return { ok: false, refused: false, error: 'That critic does not take a key' };
    const critics = this.critics;
    return checkKeyWith((k) => critics.make(id, k), key);
  }

  /** The same for the voice that reads the review out. */
  async checkVoiceKey(voice: unknown, key: unknown): Promise<KeyCheck> {
    const speaker = this.critics?.speaker;
    if (!isCriticVoice(voice) || !speaker || typeof key !== 'string') return { ok: false, refused: false, error: 'There is no such voice here' };
    return checkSpeaker((k) => speaker(voice, k), key);
  }

  private deps() {
    return { store: this.store, clock: this.clock, seed: this.seedFn, critics: this.critics };
  }

  /** A new room with a fresh code (or ServerFull: rooms already playing keep working). */
  create(settings: Settings, practice = false, cup = false): { code: string; token: string } {
    if (this.live.size >= this.maxLive) throw new ServerFull();
    for (let tries = 0; tries < 50; tries++) {
      const code = newCode(randomInt);
      // (a game made ahead of its party: the day is held to the room's own limits, by the room's own clock)
      const asked = practice ? { practiceOnly: true, readyCheck: false, practiceRound: false } : withHeldDay(sanitizeSettings(settings), this.clock.now());
      if (!this.localCritic && (asked.aiCriticBackend === 'local' || asked.aiCriticBackend === 'ollama')) delete asked.aiCriticBackend;
      const room = RoomActor.create(code, { ...asked, ...(this.fullBots ? { fullBots: true } : {}), ...(this.previewGames ? { previewGames: true } : {}) }, this.deps());
      if (!room) continue;
      this.gone.delete(code);
      this.live.set(code, room);
      if (practice) {
        for (let i = 0; i < 3; i++) room.handle('host', `practice-bot-${i}`, { type: 'lab_add_bot' });
      }
      if (cup) room.handle('host', 'open-cup', { type: 'cup_open' });
      return { code, token: this.token({ room: code, born: room.born, role: 'host' }) };
    }
    throw new Error('no free room code');
  }

  get size(): number { return this.live.size; }

  get(code: string): RoomActor | null {
    const c = String(code || '').toUpperCase();
    if (!/^[A-Z0-9]{4,8}$/.test(c)) return null;
    let room = this.live.get(c) || null;
    if (!room) {
      room = RoomActor.load(c, this.deps());
      if (room) this.live.set(c, room);
    }
    return room;
  }

  /** After a restart: load the recent rooms so their timers run again without anyone connecting. */
  recover(): number {
    let n = 0;
    for (const code of this.store.activeCodes(this.clock.now() - RECOVER_WITHIN_MS)) if (this.get(code)) n++;
    return n;
  }

  /** Drop a room from memory (it reloads from the store on next use): the debug API's restart. */
  evict(code: string): void {
    this.live.get(code)?.close();
    this.live.delete(code);
  }

  /** Put away rooms nobody has touched for `idleMs`: they leave memory (and forget any AI key);
   *  the store keeps them, so a returning screen loads them again. */
  sweep(idleMs: number): number {
    let n = 0;
    for (const [code, room] of this.live) {
      if (this.clock.now() - room.lastActivity > idleMs) { this.evict(code); n++; }   // open screens just reconnect
    }
    return n;
  }

  /** Delete rooms nobody needs any more, from memory and the store (screens still open on one are
   *  told it is gone; its code can be used again, and its old tokens name the old room). */
  purge(keepIdleMs = KEEP_IDLE_MS, keepEndedMs = KEEP_ENDED_MS): string[] {
    const now = this.clock.now();
    const gone = this.store.expired(now - keepIdleMs, now - keepEndedMs);
    const removed: string[] = [];
    for (const code of gone) {
      // a game made ahead of its party waits for its day (and a few days past it), however quiet it is
      const row = this.store.load(code);
      if (row && keptForItsDay(row.game, now)) continue;
      const room = this.live.get(code);
      // someone is still here (a TV showing the standings, a phone that just came back): keep it,
      // unless nothing at all has happened in it for the whole idle time
      const quiet = room ? now - room.lastActivity : Infinity;
      if (room && (quiet <= Math.min(keepIdleMs, keepEndedMs) || (room.screens > 0 && quiet <= keepIdleMs))) continue;
      room?.deleted(ROOM_EXPIRED);            // (a screen still open on it is told, and forgets its seat)
      this.farewell(code, ROOM_EXPIRED);
      this.live.delete(code);
      this.store.remove(code);
      removed.push(code);
    }
    this.store.pruneFeedback(now);
    return removed;
  }

  /** The host's "Delete this room now": out of memory and the store at once (the game, its events, the presses
   *  remembered), and every screen on it told so they stop trying to come back. Its old tokens name a room that
   *  is no longer there, and a later room with the same code is born later, so they never open that one either. */
  deleteNow(code: string): void {
    this.live.get(code)?.deleted(ROOM_DELETED);
    this.farewell(code, ROOM_DELETED);
    this.live.delete(code);
    this.store.remove(code);
  }

  private farewell(code: string, words: string): void {
    const now = this.clock.now();
    for (const [c, g] of this.gone) if (g.until <= now) this.gone.delete(c);
    this.gone.set(code, { words, until: now + GOODBYE_MS });
  }

  /** What a screen arriving late at a room that has just gone is told (null: there was never such a room, or it
   *  went long ago, or a new room has the code now). */
  goodbye(code: unknown): string | null {
    const c = String(code || '').toUpperCase();
    const g = this.gone.get(c);
    if (!g || this.live.has(c)) return null;
    if (g.until <= this.clock.now()) { this.gone.delete(c); return null; }
    return g.words;
  }

  token(claims: Claims): string {
    return sign(this.secret, claims);
  }

  close(): void {
    for (const r of this.live.values()) r.close();
    this.live.clear();
  }
}
