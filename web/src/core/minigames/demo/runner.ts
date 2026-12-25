// A demonstration of a mini-game, for the instructions: a short scripted match played on the game's own engine (the
// same code the room runs), on a clock of its own that can run slow and stand still while a caption says what is
// happening ("Red winds up a haymaker", then slowly, "Green dodges"). Nothing here touches a room: it is a private
// game with made-up players, stepped from a script, and what comes out is the view a shared screen would be sent.
//
//   script    who presses what, and when (ms of the demo's own time), and the beats: a caption that holds the clock
//             still for a moment, and stretches of slow motion
//   runner    `demoAt(script, realMs)`: where the demo's clock stands after that long watching (slow stretches and
//             holds counted), and which caption is up; `DemoRun.view(t)`: the game at that moment of its own time
import { commitPlan } from '../../commit';
import { projectGame } from '../../projection';
import { rng } from '../../rng';
import { Tx } from '../../tx';
import type { Game, PlayerId } from '../../types';
import type { MatchMode } from '../contracts';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, startArena } from '../runtime';
import type { ArenaView } from '../runtime';

/** The demo's players: plain names, so a caption can say who is doing what. */
export interface DemoPlayer { id: PlayerId; name: string; avatar?: string }
/** A press: at `at` ms of the demo's time, `who` does `action` (the game's own action, as a phone would send it). */
export interface DemoPress { at: number; who: PlayerId; action: unknown }
/** A beat: at `at`, the clock stands still for `hold` ms of real time under `caption`; then runs at `slow` (a share of
 *  full speed) until `until`. Either part may be left out: a caption with no hold rides along, a slow stretch needs none. */
export interface DemoBeat { at: number; caption?: string; hold?: number; slow?: number; until?: number }
export interface DemoScript {
  gameId: string;
  mode: MatchMode;
  players: DemoPlayer[];
  duelists?: [PlayerId, PlayerId];
  config?: unknown;
  presses: DemoPress[];
  beats: DemoBeat[];
  /** The demo's own length (ms of its time): it starts again from the top after this. */
  length: number;
  seed?: number;
}

/** The demo starts at this moment of a clock of its own (any fixed time: a view's times are read against it). */
export const DEMO_EPOCH = 1_600_000_000_000;

/** Where the demo's clock stands after `realMs` of watching, and the caption that is up. The demo loops. */
export function demoAt(script: DemoScript, realMs: number): { t: number; caption: string; held: boolean; lap: number } {
  const beats = [...script.beats].sort((a, b) => a.at - b.at);
  // how long one lap takes to watch: its length, the holds, and the slow stretches at their own pace
  const lapOf = (upTo: number): number => {
    let real = 0, t = 0;
    for (const b of beats) {
      if (b.at > upTo) break;
      real += Math.max(0, b.at - t); t = Math.max(t, b.at);
      real += b.hold || 0;
      if (b.slow && b.until && b.until > t) { const end = Math.min(b.until, upTo); real += (end - t) / b.slow; t = end; }
    }
    return real + Math.max(0, upTo - t);
  };
  const lapMs = Math.max(1, lapOf(script.length));
  const lap = Math.floor(Math.max(0, realMs) / lapMs);
  let left = Math.max(0, realMs) - lap * lapMs, t = 0, caption = '';
  for (const b of beats) {
    const run = Math.max(0, b.at - t);
    if (left < run) return { t: t + left, caption, held: false, lap };
    left -= run; t = Math.max(t, b.at);
    if (b.caption != null) caption = b.caption;
    if (b.hold) { if (left < b.hold) return { t, caption, held: true, lap }; left -= b.hold; }
    if (b.slow && b.until && b.until > t) {
      const span = (b.until - t) / b.slow;
      if (left < span) return { t: t + left * b.slow, caption, held: false, lap };
      left -= span; t = b.until;
    }
  }
  return { t: Math.min(script.length, t + left), caption, held: false, lap };
}

/** One playing of a script: the private game, stepped forward as it is asked for later moments. */
export class DemoRun {
  private game: Game;
  private at = 0;                 // how far the game has been played (ms of the demo's time)
  private next = 0;               // the next press to make
  private readonly presses: DemoPress[];
  private readonly rand: () => number;
  private readonly handRand: () => number;   // (the simulated hand's own: asking it must not change the game's luck)
  readonly error: string | null = null;

  constructor(readonly script: DemoScript) {
    this.presses = [...script.presses].sort((a, b) => a.at - b.at);
    this.rand = rng(script.seed ?? 7);
    this.handRand = rng((script.seed ?? 7) + 1);
    const players: Game['players'] = {};
    for (const p of script.players) players[p.id] = { name: p.name, chips: 0, ...(p.avatar ? { avatar: p.avatar } : {}) };
    // (no Ready check and no practice round: a demo is the game itself, at once)
    this.game = { phase: 'main', settings: { readyCheck: false, practiceRound: false, duelPick: 'off' }, players, gifts: {},
      currentTurn: { phase: 'duel', challengerId: script.duelists?.[0] ?? script.players[0].id, defenderId: script.duelists?.[1] ?? script.players[1]?.id, pot: 0 } };
    const tx = new Tx(this.game);
    const out = startArena(tx, script.gameId, { mode: script.mode, participants: script.players.map((p) => p.id), duelists: script.duelists, config: script.config, briefing: false, practice: false }, this.ctx(0));
    if (out.error) { this.error = out.error; return; }
    this.game = commitPlan(this.game, tx.plan(), DEMO_EPOCH).game;
  }

  private ctx(t: number) { return { now: DEMO_EPOCH + t, rng: this.rand }; }

  /** Play the game on to `t` (ms of the demo's time): every press and every deadline up to then, in order. */
  private playTo(t: number): void {
    for (let guard = 0; guard < 5000; guard++) {
      const a = arenaOf(this.game);
      if (!a || a.lifecycle !== 'active') break;
      const due = (a.deadlines || []).filter((d) => d.at <= DEMO_EPOCH + t).sort((x, y) => x.at - y.at)[0];
      const press = this.presses[this.next];
      const pressAt = press && press.at <= t ? DEMO_EPOCH + press.at : Infinity;
      if (!due && pressAt === Infinity) break;
      if (due && due.at <= pressAt) {
        const plan = arenaDeadline(this.game, due.id, { now: due.at, rng: this.rand });
        if (plan.error) break;
        this.game = commitPlan(this.game, plan, due.at).game;
      } else {
        this.next++;
        const plan = arenaAct(this.game, press.who, { action: press.action }, this.ctx(press.at));
        if (!plan.error) this.game = commitPlan(this.game, plan, DEMO_EPOCH + press.at).game;   // (a press the game refuses is just not made)
      }
    }
    this.at = t;
  }

  /** The game as the shared screen would be sent it at `t`, its clock standing at that moment. Null when it could not start. */
  view(t: number): { game: Game; av: ArenaView } | null {
    if (this.error) return null;
    if (t < this.at) throw new Error('a demo is played forwards: make a new run to start again');
    this.playTo(t);
    const now = DEMO_EPOCH + t;
    const seen = projectGame(this.game, { kind: 'tv' }, now);
    if (!seen.arenaView) return null;
    const av = { ...seen.arenaView, pausedAt: now };
    return { game: { ...seen, arenaView: av }, av };
  }

  /** What the game's own simulated hand would press for `who` at `t` (the game's `offers`): a demo can be played by it. */
  hand(t: number, who: PlayerId, skill = 0.8): unknown[] {
    if (this.error) return [];
    if (t > this.at) this.playTo(t);
    return arenaOffers(this.game, who, DEMO_EPOCH + t, this.handRand, skill);
  }

  /** One more press, no earlier than the game has been played: made as the game goes on. */
  press(p: DemoPress): void {
    if (p.at < this.at) throw new Error('a press cannot be made in the past');
    this.presses.push(p);
  }

  /** The game is over (its own ending): nothing more will happen in this run. */
  get over(): boolean { return arenaOf(this.game)?.lifecycle !== 'active'; }
}

/** A script written by playing: where the timings are the game's own business (how long a step takes, when a wall is
 *  in reach), a `pilot` presses what the game needs as it goes and `cue` says where the beats fall, and what they did
 *  is kept as an ordinary script. The same engine and the same seed give the same script every time. */
export interface DemoPilot {
  /** What to press now (asked every `TICK_MS` of the demo's time). */
  pilot: (av: ArenaView, t: number, hand: (who: PlayerId) => unknown[]) => Omit<DemoPress, 'at'>[];
  /** A beat that starts now, by a name of its own (each name fires once). */
  cue: (av: ArenaView, t: number) => (Omit<DemoBeat, 'at' | 'until'> & { key: string; slowFor?: number }) | null;
}
export const TICK_MS = 20;
export function bake(base: Omit<DemoScript, 'presses' | 'beats'> & { beats?: DemoBeat[] }, p: DemoPilot): DemoScript {
  const presses: DemoPress[] = [], beats: DemoBeat[] = [...(base.beats || [])], said = new Set<string>();
  // each tick: play what has been pressed so far up to now, ask the pilot, and put its presses into the same game
  const run = new DemoRun({ ...base, presses: [], beats: [] });
  for (let t = 0; t <= base.length; t += TICK_MS) {
    const seen = run.view(t);
    if (!seen) break;
    const beat = p.cue(seen.av, t);
    if (beat && !said.has(beat.key)) {
      said.add(beat.key);
      const { key: _key, slowFor, ...rest } = beat;
      beats.push({ at: t, ...rest, ...(rest.slow && slowFor ? { until: t + slowFor } : {}) });
    }
    for (const x of p.pilot(seen.av, t, (who) => run.hand(t, who))) { const made = { at: t, ...x }; presses.push(made); run.press(made); }
  }
  return { ...base, presses, beats: beats.sort((a, b) => a.at - b.at) };
}
