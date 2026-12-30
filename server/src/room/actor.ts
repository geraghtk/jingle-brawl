// One room: the referee for one game. Everything that changes the game goes through here, one
// thing at a time (every entry point is synchronous, so Node runs them in order):
//   a screen's intent → parse → seen this press before? → run the automatic steps that are due
//   (a deadline beats a late press) → dispatch (refused unless it's on that screen) → commit →
//   save the state and the event → re-arm the timer → send every screen its own view.
// The actor knows nothing about sockets or files: it is handed a Clock, a Store and connections,
// so the same room runs in the Node server, in tests on a fake clock, or behind another runtime.
import { randomBytes, randomInt } from 'node:crypto';
import * as A from '../../../web/src/core/actions';
import { BOT_TICK_MS, botMove, botsBusy, roomPlayed } from '../../../web/src/core/bots';
import type { BotMind } from '../../../web/src/core/bots';
import { commitPlan } from '../../../web/src/core/commit';
import { diff } from '../../../web/src/core/diff';
import { doorShut, knock, seatNamed } from '../../../web/src/core/door';
import { criticCompany, criticStuck, isDrawOff, judgeAgain, judged, mayBeJudged, stuckLonger } from '../../../web/src/core/drawoff';
import { criticIdOf, criticInfo } from '../../../web/src/core/critics';
import type { CustomCritic } from '../../../web/src/core/critics';
import { criticAliases, scrub, withNames } from '../critic/critic';
import { arenaOf } from '../../../web/src/core/minigames/runtime';
import type { DrawOffScore } from '../../../web/src/core/drawoff';
import { hostAuto } from '../../../web/src/core/hostauto';
import { dispatch, parseIntent } from '../../../web/src/core/intents';
import type { Intent } from '../../../web/src/core/intents';
import { projectGame } from '../../../web/src/core/projection';
import type { Viewer } from '../../../web/src/core/projection';
import { rng } from '../../../web/src/core/rng';
import { reportFilm } from '../../../web/src/core/film';
import type { FilmReport } from '../../../web/src/core/film';
import { dueStep } from '../../../web/src/core/scheduler';
import { HOST } from '../../../web/src/core/table';
import type { Who } from '../../../web/src/core/table';
import { Tx } from '../../../web/src/core/tx';
import type { Game, GameEvent, Plan, Settings } from '../../../web/src/core/types';
import type { JoinReq, ServerMsg } from '../../../web/src/net/protocol';
import type { EventRow, Store } from '../store/store';
import type { Critic, Provider } from '../critic/critic';
import type { Sound, Speaker } from '../critic/voice';
import { criticVoice, reviewScript, SIDES, VOICE_WAIT_MS, voiceMade } from '../../../web/src/core/criticVoice';
import type { CriticVoice } from '../../../web/src/core/criticVoice';

export interface Clock {
  now(): number;
  /** Run fn at `when` (server time); returns a cancel. */
  at(when: number, fn: () => void): () => void;
}

/** A screen's connection; close() drops it (the screen reconnects), as a restart would. */
export interface Conn { viewer: Viewer; send(msg: ServerMsg): void; close?(): void }

/** Where AI Art Critic's judge comes from: the host's own key (make), or a default (local critic, an env key, tests). */
export interface CriticSource {
  make(provider: Provider, key: string): Critic;
  /** A critic without a key from the host (the local critic, or the server's own env key), if any. */
  fallback(provider: Provider): Critic | null;
  /** What this server offers beyond the fixed list: the operator's own endpoint, if it is set up. */
  offer?(): { custom?: CustomCritic };
  /** The voice that reads the review out, with the host's key. */
  speaker?(voice: CriticVoice, key: string): Speaker;
}

export interface Deps { store: Store; clock: Clock; seed?: () => number; critics?: CriticSource }

const CRITIC_CALLS_PER_10_MIN = 12;   // a stuck loop can't run up the host's bill

export type Ack = { ok: true } | { ok: false; error: string };

export const PRESENCE_GRACE_MS = 5000;  // a phone that drops its socket is "away" only after this

export class RoomActor {
  private game: Game;
  private version: number;
  private fired = new Set<string>();
  private conns = new Set<Conn>();
  private cancelTimer: (() => void) | null = null;
  private cancelBots: (() => void) | null = null;
  private sockets = new Map<string, number>();
  private away = new Map<string, () => void>();
  private closed = false;
  /** What each screen was last sent (its view and the version), so the next send is only what changed. */
  private sent = new WeakMap<Conn, { view: Game; version: number }>();
  /** AI Art Critic's judge. Only in memory: never saved, logged, or put in any view. */
  private critic: { c: Critic; ready: boolean; error?: string; own: boolean } | null = null;
  /** The voice that reads its review out: only in memory too, with the last reading made. */
  private voice: { s: Speaker; ready: boolean; error?: string } | null = null;
  private voiceKey: string | null = null;
  /** The judge and the voice the keys above were given for. */
  private judgeFor: Provider | null;
  private voiceFor: CriticVoice | null;
  private sound: (Sound & { id: string }) | null = null;
  private judgingFor: string | null = null;
  private checkedFor: number | null = null;
  private criticCalls: number[] = [];
  /** When anyone last did anything here (an idle room is put away, forgetting its key). */
  lastActivity = 0;

  private constructor(readonly code: string, private deps: Deps, game: Game, version: number) {
    this.game = game;
    this.version = version;
    this.lastActivity = deps.clock.now();
    this.judgeFor = this.provider();
    this.voiceFor = criticVoice(game.settings);
    const fallback = this.provider() && deps.critics?.fallback(this.provider()!);
    if (fallback) this.critic = { c: fallback, ready: true, own: false };
  }

  /** A new room (null if the code is taken). */
  static create(code: string, settings: Settings, deps: Deps): RoomActor | null {
    const now = deps.clock.now();
    // the operator's endpoint: what it is called and whether it is this machine is the server's to say, never a request's
    const custom = settings.aiCriticBackend === 'custom' ? deps.critics?.offer?.().custom : undefined;
    settings = { ...settings };
    delete settings.aiCriticCustom;
    if (custom) settings.aiCriticCustom = { name: custom.name, local: custom.local };
    const game = A.newGame({ hostId: HOST, hostUid: null, settings, now });
    if (!deps.store.create(code, game, now)) return null;
    deps.store.setMeta(`origin:${code}`, JSON.stringify(game));
    const room = new RoomActor(code, deps, game, 1);
    room.schedule();
    return room;
  }

  /** A room from the store (after a restart: its timers come back from its state). */
  static load(code: string, deps: Deps): RoomActor | null {
    const row = deps.store.load(code);
    if (!row) return null;
    const room = new RoomActor(code, deps, row.game, row.version);
    // nobody is connected to a room that was just loaded: their sockets reattach
    room.markAllAway();
    room.pauseArenaAfterRestart(row.updatedAt);
    room.schedule();
    return room;
  }

  /** When this room was made: tokens carry it, so one for an earlier room with this code is refused. */
  get born(): number { return this.game.createdAt ?? 0; }

  get state(): { game: Game; version: number } {
    return { game: this.game, version: this.version };
  }

  // --- screens ---------------------------------------------------------------------------------

  attach(conn: Conn): void {
    this.lastActivity = this.now();
    this.conns.add(conn);
    conn.send({ t: 'welcome', viewer: conn.viewer.kind, ...(conn.viewer.kind === 'phone' ? { pid: conn.viewer.pid } : {}) });
    if (conn.viewer.kind === 'phone') this.connected(conn.viewer.pid, +1);
    this.sendState(conn);
    if (conn.viewer.kind === 'host') {
      if (this.provider()) conn.send(this.criticStatus());
      if (criticVoice(this.game.settings)) conn.send(this.voiceStatus());
      const log = this.deps.store.events(this.code, 0, 100000).flatMap(logLines).slice(-300);
      if (log.length) conn.send({ t: 'log', events: log });
    }
  }

  detach(conn: Conn): void {
    if (!this.conns.delete(conn)) return;
    if (conn.viewer.kind === 'phone') this.connected(conn.viewer.pid, -1);
  }

  get screens(): number {
    return this.conns.size;
  }

  // --- what people do --------------------------------------------------------------------------

  /** A press from a screen. `actionId` makes resends safe: the same press is answered, not redone. */
  handle(who: Who, actionId: string, raw: unknown): Ack {
    // put away (a restart, a sweep): not remembered, so the same press works on the room loaded next
    if (this.closed) return { ok: false, error: 'The room is restarting. Please try again.' };
    this.lastActivity = this.now();
    if (typeof actionId !== 'string' || !actionId || actionId.length > 80) return { ok: false, error: 'bad action id' };
    const seen = this.deps.store.recallAction(this.code, actionId);
    if (seen) return seen.ok ? { ok: true } : { ok: false, error: seen.error || 'refused' };
    const intent = parseIntent(raw);
    if ('error' in intent) return this.remember(actionId, { ok: false, error: intent.error });
    const moved = this.runDue();                         // a deadline that has passed wins over this press
    const seed = this.seed();
    const plan = dispatch(this.game, who, intent as Intent, { now: this.now(), rng: rng(seed) });
    const done = !plan.error && this.commit(plan, who, 'intent', { intent, seed });
    if (moved || done) this.afterChange();               // (a refused press still shows everyone what the clock just did)
    if (plan.error) return this.remember(actionId, { ok: false, error: plan.error });
    return this.remember(actionId, done ? { ok: true } : { ok: false, error: 'someone got there first' });
  }

  /** A shared screen's word on the how-to-play film (core/film.ts): refused, and nothing logged, unless it is news. */
  film(what: FilmReport): void {
    if (this.closed) return;
    if (this.commit(reportFilm(this.game, what, this.now()), HOST, 'system', { film: what })) this.afterChange();
  }

  /** A phone joining: the server picks the player id. */
  join(req: JoinReq): { pid: string; waiting?: true } | { error: string } | { taken: true; error: string } {
    if (this.closed) return { error: 'The room is restarting. Please try again.' };
    const pid = `p_${randomInt(36 ** 6).toString(36).padStart(6, '0')}`;
    const asked = { playerId: pid, name: String(req.name ?? ''), now: this.now(),
      age: typeof req.age === 'number' ? req.age : null, avatar: typeof req.avatar === 'string' ? req.avatar : null };
    // a guest who is already in the lobby, back on another device (`again`): they ask for that seat, and the host
    // says yes or no, whether or not the door is open (core/door.ts)
    const seated = seatNamed(this.game, asked.name);
    // (asked first, and nothing done: one name, one question, to somebody who already has the code)
    if (seated && req.again !== true && req.another !== true) return { taken: true, error: 'Someone with that name is already in this game.' };
    const claims = req.again === true ? seated : null;
    // the door is shut (the night has started, or the host lets each name in): they wait for the host (core/door.ts)
    if (claims || doorShut(this.game)) {
      const waits = knock(this.game, { ...asked, claims });
      if (waits.error) return { error: waits.error };
      this.commit(waits, pid, 'system', { knock: { name: A.cleanName(asked.name) } });
      this.afterChange();
      return { pid, waiting: true };
    }
    const plan = A.joinPlayer(this.game, { ...asked, uid: null });
    if (plan.error) return { error: plan.error };
    // they join "away" until their phone's socket arrives
    const tx = new Tx(this.game);
    for (const [k, v] of Object.entries(plan.updates)) tx.set(k, v);
    if (this.game.cup && !this.game.cup.host) tx.set('cup/host', pid);
    tx.set(`players/${pid}/connected`, false);
    // logged as the join took it (trimmed and cut like the player's name), never the request's raw value
    this.commit(tx.plan(), pid, 'system', { join: { name: A.cleanName(String(req.name ?? '')) } });
    this.afterChange();
    return { pid };
  }

  hasPlayer(pid: string): boolean {
    return !!this.game.players?.[pid];
  }

  /** A seat at the table, or a place at the door waiting for one. */
  hasSeat(pid: string): boolean {
    return this.hasPlayer(pid) || !!this.game.knocks?.[pid];
  }

  // --- time ------------------------------------------------------------------------------------

  /** Run every automatic host step that is due now (party-game phases, votes, the wheel …). */
  private runDue(): boolean {
    let changed = false;
    for (let guard = 0; guard < 50; guard++) {
      const now = this.now();
      const step = dueStep(hostAuto(this.game), this.fired, now, now);
      if (!step) break;
      this.fired.add(step.key);
      const seed = this.seed();
      try {
        if (this.commit(step.run(this.game, { now, rng: rng(seed) }), HOST, 'auto', { step: step.key, seed })) changed = true;
      } catch (e) {
        this.fired.delete(step.key);                       // it did not happen (the save failed): still due
        throw e;
      }
    }
    return changed;
  }

  /** What the room's bots remember between looks (core/bots.ts `BotMind`). In memory only: a restart forgets a reaction under way. */
  private botMind: BotMind = {};
  /** Practice bots (core/bots.ts): while a game they are in is on, each looks at it every tick and may press something. */
  private scheduleBots(): void {
    if (this.cancelBots || this.closed || !botsBusy(this.game, this.now())) return;
    this.cancelBots = this.deps.clock.at(this.now() + BOT_TICK_MS, () => {
      this.cancelBots = null;
      let changed = this.runDue();                       // a deadline that has passed comes first, as for a person's press
      for (const id of roomPlayed(this.game)) {
        const seed = this.seed();
        const plan = botMove(this.game, id, { now: this.now(), rng: rng(seed) }, this.botMind);
        if (plan && !plan.error && this.commit(plan, id, 'auto', { bot: true, seed })) changed = true;
      }
      if (changed) this.afterChange();
      else this.scheduleBots();
    });
  }

  private schedule(): void {
    this.scheduleBots();
    this.cancelTimer?.();
    this.cancelTimer = null;
    if (this.closed) return;
    const at = this.nextWakeAt();
    if (at == null) return;
    this.cancelTimer = this.deps.clock.at(Math.max(at, this.now()), () => {
      this.cancelTimer = null;
      if (this.runDue()) this.afterChange();
      else this.schedule();
    });
  }

  /** Next time this room needs to wake up (a Durable Objects runtime would set its alarm here). */
  nextWakeAt(): number | null {
    const now = this.now();
    const live = hostAuto(this.game).filter((s) => !this.fired.has(s.key));
    return live.length ? Math.min(...live.map((s) => s.at || now)) : null;
  }

  // --- presence --------------------------------------------------------------------------------

  private connected(pid: string, delta: number): void {
    const n = Math.max(0, (this.sockets.get(pid) || 0) + delta);
    this.sockets.set(pid, n);
    if (n > 0) {
      this.away.get(pid)?.();
      this.away.delete(pid);
      if (this.game.players?.[pid] && this.game.players[pid].connected !== true) this.setConnected(pid, true);
    } else if (!this.away.has(pid)) {
      this.away.set(pid, this.deps.clock.at(this.now() + PRESENCE_GRACE_MS, () => {
        this.away.delete(pid);
        if (!this.sockets.get(pid) && this.game.players?.[pid]?.connected) this.setConnected(pid, false);
      }));
    }
  }

  private setConnected(pid: string, on: boolean): void {
    this.commit(new Tx(this.game).set(`players/${pid}/connected`, on).plan(), pid, 'system', { connected: on });
    this.afterChange();
  }

  /** A mini-game running when the server went down is paused with the time it had then; the host resumes it. */
  private pauseArenaAfterRestart(lastSaved: number): void {
    const a = arenaOf(this.game);
    if (a?.lifecycle !== 'active') return;
    const left = Object.fromEntries(a.deadlines.map((d) => [d.id, Math.max(0, d.at - lastSaved)]));
    const tx = new Tx(this.game).set('arena', { ...a, lifecycle: 'paused', paused: { at: this.now(), left }, deadlines: [], stateVersion: a.stateVersion + 1,
      overrides: [...a.overrides, { at: this.now(), what: 'paused: the server restarted' }] }).event('⏸️ Paused: the server restarted. The host can resume.', 'duel');
    this.commit(tx.plan(), HOST, 'system', { restart: 'arena paused' });
  }

  private markAllAway(): void {
    const tx = new Tx(this.game);
    let any = false;
    for (const [id, p] of Object.entries(this.game.players || {})) if (p.connected && !p.isBot) { tx.set(`players/${id}/connected`, false); any = true; }
    if (any) this.commit(tx.plan(), HOST, 'system', { restart: true });
  }

  // --- committing ------------------------------------------------------------------------------

  private commit(plan: Plan, who: Who, kind: EventRow['kind'], body: unknown): boolean {
    if (this.closed) return false;       // put away: the room loaded after this one is the referee now
    const at = this.now();
    const { game, applied } = commitPlan(this.game, plan, at);
    if (!applied) return false;
    this.lastActivity = at;
    // saved first: if the save throws, nothing has changed here either (memory never runs ahead of
    // the store, so no screen is shown a move that a restart would undo) and the press can be retried.
    // the event keeps the plan too, so the room can be replayed from its log (replay.ts)
    this.deps.store.commit(this.code, game, this.version + 1, {
      at, who, kind, ok: true,
      body: { ...(body as object), events: plan.events, plan: { updates: plan.updates, ...(plan.claim ? { claim: plan.claim } : {}) } },
    });
    this.game = game;
    this.version++;
    if (plan.events.length) this.broadcastLog(plan.events.map((e) => ({ ...e, at })));
    // (plan.then, the Misfit Lottery's next draw, is not run from here: it is a step in hostAuto,
    // read from the saved state, so it survives a restart and is cancelled with the room's timer)
    return true;
  }

  /** Debug API (tests): write paths directly. Logged. */
  debugWrite(updates: Record<string, unknown>): void {
    const tx = new Tx(this.game);
    for (const [k, v] of Object.entries(updates)) tx.set(k, v);
    this.commit(tx.plan(), HOST, 'debug', { updates: Object.keys(updates) });
    this.fired.clear();
    this.afterChange();
  }

  private afterChange(): void {
    this.schedule();
    if (this.game.phase === 'ended' && this.critic?.own) this.forgetKey(); // the game is over: forget the host's key
    if (this.game.phase === 'ended' && this.voice) { this.voice = this.voiceKey = null; this.tellVoice(); }
    // another company's critic: the key was never for them, and is dropped before anything can be judged with it
    const judgeChanged = this.judgeFor !== this.provider();
    if (judgeChanged) { this.judgeFor = this.provider(); this.critic = null; }
    if (this.sound && !isDrawOff(this.game.minigame)) this.sound = null;
    this.checkCritic();
    this.maybeJudge();
    const views = new Map<string, Game>();                // each distinct view is worked out once
    for (const c of this.conns) {
      const key = c.viewer.kind === 'phone' ? `phone:${c.viewer.pid}` : c.viewer.kind;
      if (!views.has(key)) views.set(key, projectGame(this.game, c.viewer));
      this.sendView(c, views.get(key)!);
    }
    // (said after the views, so the console knows which critic it is about)
    if (judgeChanged) this.forgetKey();
    const voice = criticVoice(this.game.settings);
    if (this.voiceFor !== voice) { this.voiceFor = voice; this.setVoiceKey(voice ? this.voiceKey : null); }
  }

  /** The whole view the first time, then only what changed in it. */
  private sendView(conn: Conn, view: Game): void {
    const last = this.sent.get(conn);
    const now = this.now();
    if (!last) conn.send({ t: 'state', version: this.version, game: view, now });
    else {
      const updates = diff(last.view, view);
      if (!Object.keys(updates).length) { this.sent.set(conn, { view, version: last.version }); return; }
      conn.send({ t: 'patch', base: last.version, version: this.version, updates, now });
    }
    this.sent.set(conn, { view, version: this.version });
  }

  private sendState(conn: Conn): void {
    this.sent.delete(conn);
    this.sendView(conn, projectGame(this.game, conn.viewer));
  }

  private broadcastLog(events: (GameEvent & { at: number })[]): void {
    for (const c of this.conns) if (c.viewer.kind === 'host') c.send({ t: 'log', events });
  }

  private remember(actionId: string, ack: Ack): Ack {
    this.deps.store.rememberAction(this.code, actionId, ack.ok, ack.ok ? undefined : ack.error);
    return ack;
  }

  private now(): number {
    return this.deps.clock.now();
  }

  private seed(): number {
    return this.deps.seed ? this.deps.seed() : randomInt(2 ** 31);
  }

  // --- AI Art Critic's judge ----------------------------------------------------------------------

  private provider(): Provider | null {
    return criticIdOf(this.game.settings?.aiCriticBackend);
  }

  private get fallbackCritic(): Critic | null {
    return (this.provider() && this.deps.critics?.fallback(this.provider()!)) || null;
  }

  private criticStatus(): ServerMsg {
    return { t: 'critic', ready: !!this.critic?.ready, ...(this.critic ? { backend: this.critic.c.backend, ...(this.critic.own ? {} : { server: true as const }) } : {}), ...(this.critic?.error ? { error: this.critic.error } : {}) };
  }

  private tellHost(): void {
    const msg = this.criticStatus();
    for (const c of this.conns) if (c.viewer.kind === 'host') c.send(msg);
  }

  /** The host gives (or forgets) its own key. Checked once with the provider; kept in memory only. */
  setCriticKey(key: string | null): void {
    this.lastActivity = this.now();
    const provider = this.provider();
    if (!key || !provider || !criticInfo(provider).takesKey || !this.deps.critics) {
      if (this.game.criticGiven) { this.commit(new Tx(this.game).set('criticGiven', null).plan(), HOST, 'system', { critic: 'forgotten' }); this.afterChange(); }   // (the host's own choice)
      this.forgetKey();
      return;
    }
    const c = this.deps.critics.make(provider, key.slice(0, 300));
    this.critic = { c, ready: false, own: true };
    this.tellHost();
    if (this.commit(stuckLonger(this.game, this.now()), HOST, 'system', { critic: 'a new key' })) this.afterChange();
    c.check().then(() => {
      if (this.critic?.c !== c) return;
      this.critic = { c, ready: true, own: true };
      this.tellHost();
      if (this.game.phase === 'ended') return;
      // it has had a key that works (so one missing later was lost); drawings waiting for it are judged now
      const given = !this.game.criticGiven && this.commit(new Tx(this.game).set('criticGiven', true).plan(), HOST, 'system', { critic: 'ready' });
      const again = this.commit(judgeAgain(this.game, this.now()), HOST, 'auto', { critic: 'judging again' });
      if (given || again) this.afterChange();
    }).catch((e) => {
      if (this.critic?.c !== c) return;
      this.critic = { c, ready: false, own: true, error: scrub((e as Error).message, key) };
      this.tellHost();
    });
  }

  private forgetKey(): void {
    const fb = this.fallbackCritic;
    this.critic = fb ? { c: fb, ready: true, own: false } : null;
    this.tellHost();
  }

  /** The operator's endpoint is still what the room was told when it was made (a restart with another address could
   *  turn "on this machine" into "leaves the server" for duellists who were never asked). */
  private sameOperatorCritic(): boolean {
    if (this.provider() !== 'custom') return true;
    const was = this.game.settings?.aiCriticCustom, now = this.deps.critics?.offer?.().custom;
    return !!was && !!now && was.name === now.name && was.local === now.local;
  }

  // --- the voice that reads the review out ----------------------------------------------------------

  private voiceStatus(): ServerMsg {
    return { t: 'voice', ready: !!this.voice?.ready, given: !!this.voice, ...(this.voice?.error ? { error: this.voice.error } : {}) };
  }

  private tellVoice(): void {
    const msg = this.voiceStatus();
    for (const c of this.conns) if (c.viewer.kind === 'host') c.send(msg);
  }

  /** The host gives (or forgets) its ElevenLabs key. Checked once; kept in memory only. */
  setVoiceKey(key: string | null): void {
    this.lastActivity = this.now();
    const voice = criticVoice(this.game.settings);
    if (!key || !voice || !this.deps.critics?.speaker || this.game.phase === 'ended') { this.voice = this.voiceKey = null; this.tellVoice(); return; }
    const k = key.slice(0, 300), s = this.deps.critics.speaker(voice, k);
    this.voiceKey = k;
    const now = (ready: boolean, error?: string) => {
      if (ready || error ? this.voice?.s !== s : false) return;            // (another key has been given since)
      this.voice = { s, ready, ...(error ? { error } : {}) };
      this.tellVoice();
    };
    now(false);
    s.check().then(() => now(true)).catch((e) => now(false, scrub((e as Error).message, k)));
  }

  /** The reading the shared screen asks for by its id. */
  reviewSound(id: string): Sound | null {
    return this.sound && id && this.sound.id === id ? this.sound : null;
  }

  /** Have the review read, before it goes up. Null when the voice fails: a player reads it, and the host is told why. */
  private async makeReading(v: { s: Speaker; ready: boolean }, script: string): Promise<(Sound & { id: string }) | null> {
    try { return { ...await v.s.say(script), id: randomBytes(12).toString('hex') }; } catch (e) {
      if (this.voice?.s === v.s) { this.voice = { ...this.voice, error: scrub((e as Error).message, '') }; this.tellVoice(); }   // (tried again next time)
      return null;
    }
  }

  /** The reading came after the review went up without it. */
  private lateReading(startedAt: number, sound: (Sound & { id: string }) | null): void {
    const plan = voiceMade(this.game, startedAt, sound?.id ?? null, this.now());
    if (this.closed || 'error' in plan) return;                            // (that review is gone: nor may it replace a newer one's sound)
    if (sound) this.sound = sound;
    if (this.commit(plan, HOST, 'auto', { voice: sound ? 'ready' : 'failed' })) this.afterChange();
  }

  /** The critic turned out not to work: the host is told why. */
  private criticDown(c: Critic, e: unknown): string {
    const error = scrub((e as Error).message, '');
    if (this.critic?.c === c) { this.critic = { ...this.critic, ready: false, error }; this.tellHost(); }
    return error;
  }

  /** An AI Art Critic duel has begun: is its critic still working? (A key can run out during a night.) Asked once, so
   *  the host hears of it while the two are drawing. One already known not to work has been told. */
  private checkCritic(): void {
    const mg = this.game.minigame;
    if (!isDrawOff(mg) || this.checkedFor === mg.startedAt) return;
    this.checkedFor = mg.startedAt;
    const critic = this.critic;
    if (critic?.ready) critic.c.check().catch((e) => { if (!this.closed) this.criticDown(critic.c, e); });
  }

  /** A Draw Off is waiting for its judge: ask the critic (once a try), then commit the scores or why it couldn't. */
  private maybeJudge(): void {
    const mg = this.game.minigame;
    if (!isDrawOff(mg) || mg.phase !== 'judging') return;
    const { startedAt, tries } = mg;
    const attempt = `${startedAt}|${tries || 0}`;
    if (this.judgingFor === attempt) return;
    this.judgingFor = attempt;
    const waiting = () => {
      const now = this.game.minigame;
      return !this.closed && isDrawOff(now) && now.startedAt === startedAt && now.tries === tries && now.phase === 'judging';
    };
    const finish = (result: Parameters<typeof judged>[1]) => {
      if (!waiting()) return;
      if (this.commit(judged(this.game, result, this.now()), HOST, 'auto', { judged: 'failed' in result ? 'failed' : 'scored' })) this.afterChange();
    };
    // it might still judge (a new key, another try): the drawings are kept and the host is asked
    const stuck = (trouble: string) => {
      if (waiting() && this.commit(criticStuck(this.game, trouble, this.now()), HOST, 'auto', { judged: 'stuck' })) this.afterChange();
    };
    const critic = this.critic;
    // the duellists agreed to one company (or to nothing leaving the server): if the room's critic is another now, send nothing
    const company = criticCompany(this.game.settings);
    if ((mg.sentTo ?? null) !== company || !this.sameOperatorCritic()) return finish({ failed: 'the AI critic changed after the duellists were asked' });
    // no key was ever given: the host meant to pick the winner. One that worked and is gone was lost
    if (!critic) return this.game.criticGiven ? stuck('the room no longer has its key') : finish({ failed: 'no AI critic key' });
    const now = this.now();
    this.criticCalls = this.criticCalls.filter((t) => t > now - 10 * 60_000);
    if (this.criticCalls.length >= CRITIC_CALLS_PER_10_MIN) return stuck('too many critic calls, try again in a few minutes');
    this.criticCalls.push(now, now, now);
    // the critic never learns who drew what: it is told "Player A" and "Player B", and the real names go back into
    // its verdict here (server/src/room/critic-room.test.ts checks nothing it is handed carries a name)
    const aliases = criticAliases(mg.participants);
    const names = Object.fromEntries(mg.participants.map((p) => [p, this.game.players?.[p]?.name || 'Someone']));
    (async () => {
      if (!critic.ready) await critic.c.check();                              // (it was not working: is it now?)
      const scores: Record<string, DrawOffScore> = {};
      await Promise.all(mg.participants.map(async (p) => {
        const img = mayBeJudged(mg, p) ? mg.submissions?.[p] : undefined;   // (only a drawing whose artist said yes)
        scores[p] = img ? await critic.c.judge(img, mg.prompt, !!mg.paper) : { rating: 0, description: 'No drawing', critique: 'Nothing on the page!' };
      }));
      const [a, b] = mg.participants;
      const top = (scores[a].rating || 0) === (scores[b].rating || 0) ? null : (scores[a].rating > scores[b].rating ? a : b);
      const said = top ? await critic.c.verdict(mg.prompt, aliases[top], mg.participants.map((p) => ({ name: aliases[p], rating: scores[p].rating, description: scores[p].description || '' })))
        .catch(() => null) : null;
      const verdict = said ? withNames(said, mg.participants.map((p) => [aliases[p], names[p]] as [string, string])) : said;
      if (this.critic?.c === critic.c && !this.critic.ready) { this.critic = { c: critic.c, own: critic.own, ready: true }; this.tellHost(); }
      const v = this.voice;
      if (!top || !v?.ready || !waiting()) return finish({ scores, verdict });
      // the reading names nobody: it says where on the shared screen each drawing is (the winner's is on the left).
      // The critic goes on deliberating until it is made, so nobody has read the verdict before the voice says it
      const other = top === a ? b : a;
      const making = this.makeReading(v, reviewScript(scores[top], scores[other], said ? withNames(said, [[aliases[top], SIDES[0]], [aliases[other], SIDES[1]]]) : null));
      let stopWaiting = () => {};
      const late = new Promise<'late'>((r) => { stopWaiting = this.deps.clock.at(this.now() + VOICE_WAIT_MS, () => r('late')); });
      const sound = await Promise.race([making, late]);
      stopWaiting();
      if (!waiting()) return;
      if (sound === 'late') {
        finish({ scores, verdict, voice: { state: 'making' } });
        this.lateReading(startedAt, await making);
        return;
      }
      if (sound) this.sound = sound;
      finish({ scores, verdict, voice: sound ? { state: 'ready', id: sound.id, at: this.now() } : { state: 'failed' } });
    })().catch((e) => stuck(waiting() ? this.criticDown(critic.c, e) : ''));
  }

  /** The room is gone for good (the host deleted it): every screen is told, with an error that stops it reconnecting. */
  deleted(message: string): void {
    for (const c of this.conns) c.send({ t: 'error', error: message, fatal: true });
    this.critic = null;
    this.close();
  }

  close(): void {
    this.closed = true;
    for (const c of [...this.conns]) c.close?.();
    this.conns.clear();
    this.cancelTimer?.();
    this.cancelBots?.();
    for (const cancel of this.away.values()) cancel();
    this.away.clear();
  }
}

function logLines(e: EventRow): (GameEvent & { at: number })[] {
  const events = (e.body as { events?: GameEvent[] } | null)?.events || [];
  return events.map((x) => ({ ...x, at: e.at }));
}
