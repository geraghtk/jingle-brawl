import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { heldBack, CUE_NAMES, cueNotes, cuePhrase, keepAwake, MAX_VOICES, wake, noteTones, play, playOn, playSampleOn, SAMPLE_VOICES, renderCue, rigFor, toCut, VARY, variation, VOICES } from './sound';
import type { Cue, Sounding } from './sound';

const ALL: Cue[] = ['jump', 'right', 'wrong', 'pass', 'doom', 'tick', 'fanfare', 'ding', 'thud', 'go', 'horn', 'clank', 'bell', 'whoosh', 'peg', 'land'];

// ---- a pretend AudioContext: records what is made, connected, scheduled, stopped and let go of --------
class Param {
  value = 0;
  events: [string, number, number][] = [];
  setValueAtTime(v: number, t: number) { this.events.push(['set', v, t]); return this; }
  linearRampToValueAtTime(v: number, t: number) { this.events.push(['lin', v, t]); return this; }
  exponentialRampToValueAtTime(v: number, t: number) {
    if (!(v > 0)) throw new Error(`exponential ramp to ${v}`);                 // a real one throws too
    this.events.push(['exp', v, t]); return this;
  }
  setTargetAtTime(v: number, t: number) { this.events.push(['target', v, t]); return this; }
  cancelScheduledValues(t: number) { this.events.push(['cancel', 0, t]); return this; }
  cancelAndHoldAtTime(t: number) { this.events.push(['hold', 0, t]); return this; }
}
class FakeNode {
  outs: unknown[] = [];
  freed = false;
  constructor(public ctx: FakeCtx, public kind: string) { ctx.made.push(this); }
  connect<T>(d: T): T { this.outs.push(d); return d; }
  disconnect() { this.freed = true; }
}
class FakeSource extends FakeNode {
  started?: number; stopped?: number; onended: null | (() => void) = null;
  start(t = 0) { this.started = t; }
  stop(t = 0) { this.stopped = t; }
}
class FakeOsc extends FakeSource { type = 'sine'; frequency = new Param(); detune = new Param(); }
class FakeGain extends FakeNode { gain = new Param(); }
class FakeFilter extends FakeNode { type = 'lowpass'; frequency = new Param(); Q = new Param(); }
class FakeCtx {
  made: FakeNode[] = [];
  sampleRate = 8000;
  currentTime = 0;
  destination = { kind: 'destination' };
  createOscillator() { return new FakeOsc(this, 'osc'); }
  createGain() { return new FakeGain(this, 'gain'); }
  createBiquadFilter() { return new FakeFilter(this, 'filter'); }
  createBufferSource() { return Object.assign(new FakeSource(this, 'buffer'), { buffer: null, loop: false, playbackRate: new Param() }); }
  createStereoPanner() { return Object.assign(new FakeNode(this, 'panner'), { pan: new Param() }); }
  createConvolver() { return Object.assign(new FakeNode(this, 'convolver'), { buffer: null }); }
  createDynamicsCompressor() {
    return Object.assign(new FakeNode(this, 'compressor'), { threshold: new Param(), knee: new Param(), ratio: new Param(), attack: new Param(), release: new Param() });
  }
  createBuffer(channels: number, n: number) {
    const data = Array.from({ length: channels }, () => new Float32Array(n));
    return { getChannelData: (i: number) => data[i], length: n, numberOfChannels: channels };
  }
}
const fake = () => new FakeCtx() as unknown as FakeCtx & BaseAudioContext;
const still = () => 0.5;                         // no variation at all

/** What one cue makes, in a room that has already played everything once (the room's own nodes are made once). */
function rendered(cue: Cue, pitch = 1) {
  const ctx = fake();
  for (const c of ALL) renderCue(ctx, c, 1, 0, still);
  const from = ctx.made.length;
  const s = renderCue(ctx, cue, pitch, 0, still);
  return { ctx, s, nodes: ctx.made.slice(from) };
}

describe('the sound effects', () => {
  it('every cue is a short phrase on real instruments, within hearing', () => {
    expect(CUE_NAMES).toEqual(ALL);
    for (const cue of ALL) {
      const notes = cueNotes(cue);
      expect(notes.length, cue).toBeGreaterThan(0);
      for (const n of notes) {
        const [voice, f, at, len, level] = n;
        expect(['chime', 'mallet', 'pluck', 'brass', 'drum', 'air', 'tin'], cue).toContain(voice);
        expect(f, cue).toBeGreaterThan(40); expect(f, cue).toBeLessThan(4000);
        for (const tone of noteTones(n)) { expect(tone, cue).toBeGreaterThan(40); expect(tone, cue).toBeLessThan(4000); }
        expect(at, cue).toBeGreaterThanOrEqual(0); expect(at + len, cue).toBeLessThan(2.2);
        expect(level, cue).toBeGreaterThan(0); expect(level, cue).toBeLessThanOrEqual(1);
      }
    }
  });
  it('no cue is a bare square or sawtooth beep (the old 8-bit sound): those waves only ever go through a filter', () => {
    const src = readFileSync(new URL('./sound.ts', import.meta.url), 'utf8');
    expect(src).not.toMatch(/'square'/);
    // a saw is only ever connected to a low-pass filter (`lp`), never straight to the output
    for (const m of src.matchAll(/osc\(r, 'sawtooth',[^)]*\)/g)) expect(m[0]).toMatch(/, lp(, -?\d+)?\)$/);
    // and as built: every saw of every cue feeds a low-pass and nothing else
    for (const cue of ALL) {
      for (const n of rendered(cue).nodes) {
        if (n instanceof FakeOsc && n.type === 'sawtooth') {
          expect(n.outs.length, cue).toBeGreaterThan(0);
          for (const d of n.outs) expect(d instanceof FakeFilter && d.type === 'lowpass', cue).toBe(true);
        }
        if (n instanceof FakeOsc) expect(n.type, cue).not.toBe('square');
      }
    }
  });
  it('a pitch lifts every note of a cue by the same step', () => {
    const base = cueNotes('ding'), up = cueNotes('ding', 1.5);
    up.forEach((n, i) => { expect(n[1]).toBeCloseTo(base[i][1] * 1.5); expect(n[2]).toBe(base[i][2]); });
  });
  it('playing with no audio (a test, a server) is silent, not an error', () => {
    expect(() => play('fanfare')).not.toThrow();
  });

  it('every cue is a phrase: a top, a body and a tail, at least three layers in all', () => {
    for (const cue of ALL) {
      const p = cuePhrase(cue);
      expect(p.top.length, `${cue} top`).toBeGreaterThan(0);
      expect(p.body.length, `${cue} body`).toBeGreaterThan(0);
      expect(p.tail.length, `${cue} tail`).toBeGreaterThan(0);
      expect(p.top.length + p.body.length + p.tail.length, cue).toBeGreaterThanOrEqual(3);
      // the tail rings on: it ends no sooner than the body does
      const ends = (ns: typeof p.body) => Math.max(...ns.map(([, , at, len]) => at + len));
      expect(ends(p.tail), cue).toBeGreaterThanOrEqual(ends(p.body) - 0.05);
    }
  });

  it('the cues keep their length (the games are timed to them): a tick stays short, nothing runs long', () => {
    const length = (c: Cue) => Math.max(...cueNotes(c).map(([, , at, len]) => at + len));
    expect(length('tick')).toBeLessThanOrEqual(0.1);
    expect(length('thud')).toBeLessThanOrEqual(0.3);
    expect(length('ding')).toBeLessThanOrEqual(0.6);
    expect(length('clank')).toBeLessThanOrEqual(0.35);
    expect(length('peg')).toBeLessThanOrEqual(0.08);            // the wheel's pegs: up to 14 a second, so each is over before the next
    expect(length('land')).toBeLessThan(1);
    for (const c of ALL) expect(length(c), c).toBeLessThan(2);
  });

  it('a repeat is never quite the same: a few cents, a few ms, about a dB, and no more', () => {
    const lo = variation(() => 0), hi = variation(() => 0.999999);
    expect(lo.cents).toBeCloseTo(-VARY.cents); expect(hi.cents).toBeCloseTo(VARY.cents, 3);
    expect(lo.delay).toBe(0); expect(hi.delay).toBeLessThanOrEqual(VARY.delay);
    expect(lo.db).toBeCloseTo(-1); expect(hi.db).toBeCloseTo(1, 3);
    let seed = 7;
    const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 500; i++) {
      const v = variation(rand);
      expect(Math.abs(v.cents)).toBeLessThanOrEqual(VARY.cents);
      expect(v.ratio).toBeGreaterThan(0.996); expect(v.ratio).toBeLessThan(1.004);
      expect(v.delay).toBeGreaterThanOrEqual(0); expect(v.delay).toBeLessThanOrEqual(0.004);
      expect(Math.abs(20 * Math.log10(v.gain))).toBeLessThanOrEqual(1.0001);
      expect(Math.abs(v.pan)).toBeLessThanOrEqual(VARY.pan);
    }
    // the same random source plays the same sound: tests and the offline renderer are repeatable
    const tones = (r: () => number) => {
      const ctx = fake(); renderCue(ctx, 'go', 1, 0, r);
      return ctx.made.filter((n): n is FakeOsc => n instanceof FakeOsc).map((o) => o.frequency.events[0][1]);
    };
    const seq = (s: number) => { let x = s; return () => ((x = (x * 16807) % 2147483647) / 2147483647); };
    expect(tones(seq(3))).toEqual(tones(seq(3)));
    expect(tones(seq(3))).not.toEqual(tones(seq(4)));
  });

  it('a cue costs a phone little: a tick, a ding and a thud under ten nodes, the busiest under thirty', () => {
    const budget: Partial<Record<Cue, number>> = { tick: 10, ding: 10, thud: 10, peg: 10 };
    for (const cue of ALL) {
      const { nodes, s } = rendered(cue);
      expect(nodes.length, cue).toBe(s.nodes);
      expect(nodes.length, cue).toBeLessThanOrEqual(budget[cue] ?? 26);
    }
  });

  it('a cue can be played softly (the phone of a duellist beside the shared screen): every note scaled (the faintest partials dropped)', () => {
    const peaks = (level: number) => {
      const ctx = fake();
      for (const c of ALL) renderCue(ctx, c, 1, 0, still);
      const from = ctx.made.length;
      const s = renderCue(ctx, 'land', 1, 0, still, level);
      const gains = ctx.made.slice(from).filter((n): n is FakeGain => n instanceof FakeGain);
      return { s, peak: Math.max(...gains.flatMap((g) => g.gain.events.map(([, v]) => v))) };
    };
    const full = peaks(1), soft = peaks(0.3);
    expect(soft.s.nodes).toBeLessThanOrEqual(full.s.nodes);
    expect(soft.peak).toBeCloseTo(full.peak * 0.3, 4);
  });

  it('the pegs of the wheel, fourteen a second for a second, stay under the voice cap without cutting the landing', () => {
    const ctx = fake();
    for (let i = 0; i < 14; i++) { ctx.currentTime = i / 14; playOn(ctx, 'peg', 1 - i * 0.01, still); }
    const land = playOn(ctx, 'land', 1, still);
    expect(land.end).toBeGreaterThan(ctx.currentTime + 0.5);
  });

  it('every node a cue makes is stopped, and let go of once its sound is over', () => {
    for (const cue of ALL) {
      const { nodes } = rendered(cue);
      const sources = nodes.filter((n): n is FakeSource => n instanceof FakeSource);
      expect(sources.length, cue).toBeGreaterThan(0);
      for (const s of sources) { expect(s.started, cue).toBeDefined(); expect(s.stopped, cue).toBeGreaterThan(s.started!); }
      expect(nodes.some((n) => n.freed), cue).toBe(false);          // nothing let go of while it sounds
      for (const s of sources) s.onended?.();
      expect(nodes.filter((n) => !n.freed).map((n) => n.kind), cue).toEqual([]);
    }
  });

  it('a cue is spread left to right, and works without a panner (an old browser)', () => {
    const { nodes } = rendered('fanfare');
    expect(nodes.filter((n) => n.kind === 'panner').length).toBeGreaterThanOrEqual(2);
    const ctx = fake() as unknown as Omit<FakeCtx, "createStereoPanner"> & { made: FakeNode[]; createStereoPanner?: unknown };
    ctx.createStereoPanner = undefined;
    expect(() => renderCue(ctx as unknown as BaseAudioContext, 'fanfare', 1, 0, still)).not.toThrow();
    expect(ctx.made.some((n) => n.kind === 'panner')).toBe(false);
  });

  it('the voice cap: past it, the oldest cues are cut, never the new one', () => {
    const s = (start: number, voices: number, end = 10) => ({ start, end, voices });
    const live = [s(0.2, 10), s(0.1, 10), s(0.3, 10)];
    const { keep, cut } = toCut(live, 0.5, 8, 32);
    expect(cut.map((x) => x.start)).toEqual([0.1]);
    expect(keep.map((x) => x.start)).toEqual([0.2, 0.3]);
    expect(toCut([s(0, 30, 0.4)], 0.5, 8, 32).keep).toEqual([]);     // one that has ended does not count
    expect(toCut([s(0, 20)], 0.5, 8, 32).cut).toEqual([]);

    // played for real, many at once: what sounds stays under the cap, and the cut ones fade and stop now
    const ctx = fake();
    const played: Sounding[] = [];
    for (let i = 0; i < 20; i++) played.push(playOn(ctx, 'bell', 1, still));
    const sounding = toCut(played, ctx.currentTime, 0, Infinity).keep.filter((x) => x.end > 0.09);
    expect(sounding.reduce((n, x) => n + x.voices, 0)).toBeLessThanOrEqual(MAX_VOICES);
    expect(played.at(-1)!.end).toBeGreaterThan(1);
    const first = played[0];
    expect(first.end).toBeLessThanOrEqual(0.08 + 1e-9);
    for (const src of first.srcs as unknown as FakeSource[]) expect(src.stopped).toBeCloseTo(0.08);
    for (const g of first.gains as unknown as FakeGain[]) expect(g.gain.events.some(([k]) => k === 'target')).toBe(true);
  });

  it('the music still plays on the same instruments, and lets each note go', () => {
    const ctx = fake();
    const rig = rigFor(ctx);
    const voices = Object.keys(VOICES) as (keyof typeof VOICES)[];
    for (const v of voices) VOICES[v](rig, 440, 0, 0.3, 0.6);          // the room's send buses are made once, here
    const from = ctx.made.length;
    for (const v of voices) {
      for (const len of [0.05, 0.3, 1.4]) expect(() => VOICES[v](rig, 440, 0.1, len, 0.6), `${v} ${len}`).not.toThrow();
    }
    const made = ctx.made.slice(from);
    for (const n of made) if (n instanceof FakeSource) n.onended?.();
    expect(made.length).toBeGreaterThan(0);
    expect(made.filter((n) => !n.freed).map((n) => n.kind)).toEqual([]);
  });
  it('a recording plays once, at its rate within an octave, through the rig, under the voice cap, and is let go of', () => {
    const ctx = fake();
    const buffer = { duration: 0.4 } as unknown as AudioBuffer;
    const s = playSampleOn(ctx, buffer, 1.5, still, 0.5);
    const src = ctx.made.find((n) => n.kind === 'buffer' && (n as unknown as { buffer: unknown }).buffer === buffer) as unknown as FakeSource & { playbackRate: Param };
    expect(src.started).toBeGreaterThan(0);
    expect(src.playbackRate.value).toBeCloseTo(1.5, 1);
    expect(s.end - s.start).toBeCloseTo(0.4 / src.playbackRate.value, 3);
    expect(s.voices).toBe(SAMPLE_VOICES);
    const wild = playSampleOn(ctx, buffer, 9, still);
    expect(wild.end - wild.start).toBeCloseTo(0.2, 2);            // 2x at most
    // a busy screen: recordings and cues share the cap, the oldest fade out first
    const played = Array.from({ length: 20 }, () => playSampleOn(ctx, buffer, 1, still));
    expect(played.filter((p) => p.end > ctx.currentTime + 0.1).length * SAMPLE_VOICES).toBeLessThanOrEqual(MAX_VOICES);
    src.onended?.();
    expect(ctx.made.filter((n) => s.srcs.includes(n as never)).every((n) => n.freed)).toBe(true);
  });
  it('a context the browser put to sleep (a locked phone, a call, a tab in the background) is woken by the next sound or touch', async () => {
    const ctxOf = (state: string) => { let n = 0; const c = { state, resume: () => { n++; return Promise.reject(new Error('no gesture yet')); }, addEventListener: () => {} }; return { c: c as unknown as BaseAudioContext, n: () => n }; };
    for (const state of ['suspended', 'interrupted']) { const x = ctxOf(state); wake(x.c); expect(x.n(), state).toBe(1); }
    for (const state of ['running', 'closed']) { const x = ctxOf(state); wake(x.c); expect(x.n(), state).toBe(0); }
    await Promise.resolve();                                   // a refused resume is caught, not an unhandled error
    const x = ctxOf('suspended');
    const on: Record<string, () => void> = {};
    const page = { visibilityState: 'visible' as DocumentVisibilityState, addEventListener: (t: string, f: () => void) => { on[t] = f; } };
    keepAwake(x.c, page as unknown as Document);
    expect(Object.keys(on).sort()).toEqual(['keydown', 'pointerdown', 'touchend', 'visibilitychange']);
    on.pointerdown(); expect(x.n()).toBe(1);
    page.visibilityState = 'hidden'; on.visibilitychange(); expect(x.n()).toBe(1);      // not while the tab is away
    page.visibilityState = 'visible'; on.visibilitychange(); expect(x.n()).toBe(2);     // as it comes back
  });
});

it('sound is held back only on a page nobody has touched, and only while the browser keeps it asleep', () => {
  expect(heldBack({ state: 'suspended' }, false)).toBe(true);
  expect(heldBack({ state: 'suspended' }, undefined)).toBe(true);   // (a browser that does not say)
  expect(heldBack({ state: 'suspended' }, true)).toBe(false);       // (asleep after a touch: wake brings it back)
  expect(heldBack({ state: 'running' }, false)).toBe(false);        // (a browser that allows it anyway)
});
