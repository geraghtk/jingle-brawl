// Sound effects, made on the spot with Web Audio (no files to load). Muted per device (the choice is
// remembered); silent until the page has been touched, as browsers require.
//
// Each cue is a short phrase (`CUES`): a top (the strike, the first thing heard), a body (the notes) and a
// tail (what rings on), played on small instruments (`VOICES`): a chime, a mallet, a plucked string, a
// brass section, a drum, a gust of air, struck tin. They are built from sine partials, filtered noise and
// filtered saws with real envelopes, placed left to right and sent into a room, so they sound like toys
// and bells rather than a 1980s computer (Kevin, 2026-11-18: the bare beeps were "too 8 bit"; 2026-11-28:
// "some of the sounds are rudimentary", so each voice got its layers and each cue its phrase).
// The score is data (`cueNotes`, `cuePhrase`), kept apart from the Web Audio so it can be checked without a
// browser; `renderCue` plays a cue into any context (the live one, or an offline one: tools/sound/render.mjs).
//
// A TV hears many events at once (a boxing match is a burst of blows), and phones are weak: a cue is a few
// dozen nodes at most, every node is stopped and let go when its sound ends, and past `MAX_VOICES` notes
// sounding the oldest cue is faded out to make room.

export type Cue = 'jump' | 'right' | 'wrong' | 'pass' | 'doom' | 'tick' | 'fanfare' | 'ding' | 'thud' | 'go' | 'horn' | 'clank' | 'bell' | 'whoosh' | 'peg' | 'land';
export type Voice = 'chime' | 'mallet' | 'pluck' | 'brass' | 'drum' | 'air' | 'tin';
export const CUE_NAMES: Cue[] = ['jump', 'right', 'wrong', 'pass', 'doom', 'tick', 'fanfare', 'ding', 'thud', 'go', 'horn', 'clank', 'bell', 'whoosh', 'peg', 'land'];

/** How a note is played, beyond its pitch, time and loudness. */
export interface NoteOpts {
  /** Where it sounds, -1 (left) to 1 (right); the middle if not said. */
  pan?: number;
  /** How much of it goes into the room; else the instrument's own (`SEND`). */
  send?: number;
  /** Fewer layers: an inner voice, a quiet echo (and fewer nodes). */
  lite?: boolean;
  /** Brass: what each player of the section plays, as multiples of the note (a chord); else all three on it. */
  chord?: number[];
  /** Brass: the line moves on, tongued: [seconds after the start, multiple of the note]. */
  steps?: [number, number][];
  /** Drum: a roll, not one hit. */
  roll?: boolean;
  /** Air: sweeping up (a swell), not down (something going past). */
  up?: boolean;
}
/** A note: instrument, frequency (Hz), start (s), length (s), loudness (0 to 1, default 1), how. */
export type Note = [Voice, number, number, number, number?, NoteOpts?];
/** A cue: the first thing heard, the notes, and what rings on after. */
export interface Phrase { top: Note[]; body: Note[]; tail: Note[] }

const KEY = 'jb_muted';

export function muted(): boolean {
  try { return localStorage.getItem(KEY) === '1'; } catch { return false; }
}
export function setMuted(m: boolean): void {
  try { localStorage.setItem(KEY, m ? '1' : '0'); } catch { /* private mode: muting just isn't remembered */ }
}

// A cue keeps the meaning and about the length of the one it replaced: the games are timed to them.
const CUES: Record<Cue, Phrase> = {
  // the Gremlin hops: a swish up, two wooden steps, a sparkle where it lands
  jump: {
    top: [['air', 1300, 0, 0.12, 0.22, { up: true }]],
    body: [['mallet', 587, 0, 0.16, 0.8, { pan: -0.15 }], ['mallet', 880, 0.08, 0.22, 1, { pan: 0.15 }]],
    tail: [['chime', 1760, 0.09, 0.35, 0.18, { lite: true, pan: 0.15 }]],
  },
  // a right answer: a glint, two bells climbing a fifth, the octave ringing on
  right: {
    top: [['tin', 3136, 0, 0.03, 0.16]],
    body: [['chime', 784, 0, 0.45, 0.8, { pan: -0.15 }], ['chime', 1175, 0.09, 0.7, 1, { pan: 0.15 }]],
    tail: [['chime', 1568, 0.18, 0.78, 0.22, { pan: 0.15 }]],
  },
  // a wrong one: a twang, a step down with a muted horn under it, a sigh
  wrong: {
    top: [['pluck', 233, 0, 0.2, 0.9, { pan: -0.12 }]],
    body: [['pluck', 175, 0.13, 0.32, 1, { pan: 0.12 }], ['brass', 175, 0.13, 0.3, 0.28, { pan: 0.12, chord: [1, 0.5] }], ['drum', 82, 0.13, 0.22, 0.6, { lite: true }]],
    tail: [['air', 300, 0.16, 0.28, 0.22]],
  },
  // it is passed on: it flies off one way, two knocks, a glint the other way
  pass: {
    top: [['tin', 1760, 0, 0.03, 0.16, { pan: 0.25 }]],
    body: [['air', 900, 0, 0.22, 0.7, { pan: -0.25 }], ['mallet', 880, 0.02, 0.14, 0.6, { pan: -0.1 }], ['mallet', 587, 0.1, 0.2, 0.7, { pan: 0.25 }]],
    tail: [['chime', 1175, 0.12, 0.4, 0.16, { lite: true, pan: 0.25 }]],
  },
  // it goes berserk: diminished brass sinking, then the floor drops out (a boom, low brass, a gust)
  doom: {
    top: [['brass', 147, 0, 0.5, 1, { pan: -0.15, chord: [1, 1.189, 1.414] }]],
    body: [['brass', 104, 0.28, 0.65, 1, { pan: 0.15, chord: [1, 1, 1.414] }], ['drum', 55, 0.62, 0.9, 1, { lite: true }]],
    tail: [['brass', 73, 0.62, 0.9, 0.9, { chord: [1, 1, 1.5] }], ['air', 260, 0.6, 0.8, 0.8, { lite: true }]],
  },
  // a clock's tick (once a second: short and tight, the same every time but for a hair)
  tick: {
    top: [['tin', 2600, 0, 0.025, 0.85]],
    body: [['mallet', 1568, 0, 0.07, 1]],
    tail: [['mallet', 784, 0.004, 0.09, 0.45, { lite: true }]],
  },
  // a win: the section runs up in fourths, holds the chord over a drum roll, a bell on top
  fanfare: {
    top: [['chime', 2093, 0.36, 0.75, 0.4, { pan: 0.25 }]],
    body: [['brass', 523, 0, 0.34, 1, { chord: [1, 1, 0.75], steps: [[0.12, 1.26], [0.24, 1.5]] }], ['brass', 1047, 0.36, 0.6, 1, { chord: [1, 0.749, 0.63] }]],
    tail: [['drum', 65, 0.36, 0.8, 0.55, { roll: true }]],
  },
  // a sleigh bell (a ringer; played many times in a row, climbing): a jingle, the bell, its fifth ringing on
  ding: {
    top: [['tin', 2638, 0, 0.03, 0.5]],
    body: [['chime', 1319, 0, 0.45, 1]],
    tail: [['chime', 1976, 0.015, 0.55, 0.45, { lite: true }]],
  },
  // a ring in the snow, a blow landing (in bursts): a slap, the thump, a lower boom under it
  thud: {
    top: [['air', 1800, 0, 0.03, 0.35]],
    body: [['drum', 105, 0, 0.18, 1, { lite: true }]],
    tail: [['drum', 66, 0.015, 0.26, 0.45, { lite: true }]],
  },
  // the start: the section lifts a fifth into a bell, air swelling under it
  go: {
    top: [['chime', 1568, 0.12, 0.75, 0.5, { pan: 0.2 }], ['tin', 3136, 0.12, 0.04, 0.18, { pan: 0.2 }]],
    body: [['brass', 523, 0, 0.45, 0.95, { chord: [1, 1, 0.75], steps: [[0.12, 1.5]] }]],
    tail: [['air', 600, 0, 0.55, 0.35, { up: true, pan: -0.2 }]],
  },
  // time's up: a breath, the horn chord with a low horn beside it, a drum, the breath out
  horn: {
    top: [['air', 1100, 0, 0.09, 0.3]],
    body: [['brass', 233, 0, 0.7, 1, { chord: [1, 0.751, 0.502] }], ['brass', 117, 0.04, 0.68, 0.35, { lite: true, pan: 0.2 }]],
    tail: [['drum', 58, 0, 0.45, 0.2], ['air', 220, 0.6, 0.45, 0.25, { lite: true }]],
  },
  // tin on tin (in bursts): the edge, the clank and its knock, the ring after
  clank: {
    top: [['tin', 2150, 0, 0.03, 0.5]],
    body: [['tin', 430, 0, 0.16, 1, { lite: true }], ['drum', 150, 0, 0.09, 0.8]],
    tail: [['tin', 645, 0.02, 0.3, 0.3, { lite: true, pan: 0.15 }]],
  },
  // the ring bell: two strikes, a little apart, and the hum under them
  bell: {
    top: [['tin', 1320, 0, 0.05, 0.3, { pan: -0.12 }]],
    body: [['chime', 660, 0, 1.1, 1, { pan: -0.12 }], ['chime', 660, 0.24, 1.3, 0.95, { pan: 0.12 }]],
    tail: [['chime', 330, 0.24, 1.7, 0.22, { lite: true, pan: -0.12 }]],
  },
  // a punch through the air: left to right
  whoosh: {
    top: [['air', 2200, 0, 0.07, 0.22, { pan: -0.35 }]],
    body: [['air', 700, 0, 0.2, 1]],
    tail: [['air', 380, 0.07, 0.22, 0.3, { pan: 0.35 }]],
  },
  // a peg flicking the wheel's pointer (up to about 14 a second, falling in pitch as it slows): a dry tick of
  // tin, a little wooden knock, its hollow under it; short and soft, so a run of them is a patter, not a buzz
  peg: {
    top: [['tin', 3300, 0, 0.016, 0.4]],
    body: [['mallet', 1397, 0, 0.045, 0.85]],
    tail: [['mallet', 698, 0.003, 0.06, 0.35, { lite: true }]],
  },
  // the wheel lands: a bright bell with a glint, the section lifting a fourth under it, a swell of air
  land: {
    top: [['tin', 3136, 0, 0.03, 0.3], ['chime', 1568, 0, 0.7, 0.75, { pan: 0.15 }]],
    body: [['brass', 392, 0, 0.5, 0.9, { chord: [1, 1.26, 1.5], steps: [[0.12, 1.335]] }]],
    tail: [['chime', 2093, 0.12, 0.8, 0.35, { lite: true, pan: 0.15 }], ['air', 700, 0, 0.36, 0.25, { up: true, lite: true, pan: -0.2 }]],
  },
};

/** A cue as written: its top, body and tail. */
export function cuePhrase(cue: Cue): Phrase { return CUES[cue]; }

/** A cue's notes, `pitch` times higher (a run of ringers climbs). */
export function cueNotes(cue: Cue, pitch = 1): Note[] {
  const p = CUES[cue];
  return [...p.top, ...p.body, ...p.tail].map(([v, f, at, len, level, opts]) => [v, f * pitch, at, len, level ?? 1, opts]);
}

/** Every pitch a note sounds (a brass chord or run sounds several). */
export function noteTones([, f, , , , o]: Note): number[] {
  const chord = o?.chord ?? [1];
  return chord.flatMap((k) => [f * k, ...(o?.steps ?? []).map(([, s]) => f * k * s)]);
}

// ---- small differences, so a repeat is never the same sound twice --------------------------------------
/** How far one play may stray: pitch (cents), start (s), loudness (dB), place. */
export const VARY = { cents: 6, delay: 0.004, db: 1, pan: 0.06 };
export interface Variation { cents: number; ratio: number; delay: number; db: number; gain: number; pan: number }

let random: () => number = Math.random;
/** Where the differences come from (a test makes them repeatable); no argument: back to Math.random. */
export function setSoundRandom(fn: () => number = Math.random): void { random = fn; }

export function variation(rand: () => number = random): Variation {
  const signed = () => rand() * 2 - 1;
  const cents = signed() * VARY.cents;
  const delay = rand() * VARY.delay;
  const db = signed() * VARY.db;
  return { cents, ratio: 2 ** (cents / 1200), delay, db, gain: 10 ** (db / 20), pan: signed() * VARY.pan };
}

// ---- the room ----------------------------------------------------------------------------------------
export interface Rig<C extends BaseAudioContext = AudioContext> { ctx: C; out: GainNode; wet: GainNode; noise: AudioBuffer }
const rigs = new WeakMap<BaseAudioContext, Rig<BaseAudioContext>>();
let liveRig: Rig | null = null;

/** A first few walls (ms, loudness) before the room's tail: what makes it a room rather than a wash. */
const EARLY: [number, number][] = [[11, 0.55], [17, 0.42], [23, 0.36], [31, 0.3], [43, 0.22], [57, 0.16]];
const ROOM_S = 2.2, T60 = 1.7, PRE_S = 0.012;

/** The room's impulse: early reflections, then a tail of noise that darkens as it dies (the air takes the highs first). */
function roomImpulse(ctx: BaseAudioContext): AudioBuffer {
  const sr = ctx.sampleRate, n = Math.floor(sr * ROOM_S);
  const buf = ctx.createBuffer(2, n, sr);
  for (let ch = 0; ch < 2; ch++) {
    const d = buf.getChannelData(ch);
    let lp = 0;
    for (let i = Math.floor(PRE_S * sr); i < n; i++) {
      const t = i / sr - PRE_S;
      const bright = 0.06 + 0.5 * Math.exp(-t * 1.8);
      lp += bright * ((Math.random() * 2 - 1) - lp);
      d[i] = lp * Math.exp((-6.9 * t) / T60) * Math.min(1, t / 0.035);
    }
    // the right ear hears each wall a hair later and some upside down: width without a second room
    EARLY.forEach(([ms, amp], k) => {
      const i = Math.floor(((ms + (ch ? 0.7 + k * 0.3 : 0)) / 1000) * sr);
      if (i < n) d[i] += amp * 0.35 * (ch && k % 2 ? -1 : 1);
    });
  }
  return buf;
}

/** The output chain on any context: a compressor (several cues at once don't pump), a peak catcher, the room. */
export function rigFor<C extends BaseAudioContext>(ctx: C): Rig<C> {
  const known = rigs.get(ctx);
  if (known) return known as Rig<C>;
  const catcher = ctx.createDynamicsCompressor();        // the last word on peaks: nothing past about -1 dBFS
  catcher.threshold.value = -4; catcher.knee.value = 0; catcher.ratio.value = 20; catcher.attack.value = 0.001; catcher.release.value = 0.08;
  catcher.connect(ctx.destination);
  const master = ctx.createDynamicsCompressor();
  master.threshold.value = -14; master.ratio.value = 4; master.attack.value = 0.003; master.release.value = 0.2;
  master.connect(catcher);
  const out = ctx.createGain(); out.gain.value = 0.55; out.connect(master);
  const room = ctx.createConvolver(); room.buffer = roomImpulse(ctx);
  const wet = ctx.createGain(); wet.gain.value = 1;
  wet.connect(room).connect(master);
  const sr = ctx.sampleRate;
  const noise = ctx.createBuffer(1, sr, sr);
  const nd = noise.getChannelData(0); for (let i = 0; i < sr; i++) nd[i] = Math.random() * 2 - 1;
  const rig: Rig<C> = { ctx, out, wet, noise };
  rigs.set(ctx, rig);
  return rig;
}

export function getRig(): Rig | null {
  if (liveRig) return liveRig;
  const AC = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AC) return null;
  liveRig = rigFor(new AC());
  keepAwake(liveRig.ctx);
  return liveRig;
}

/** Wake a context the browser has put to sleep. A phone that locks, a tab in the background, a call or another app's
 *  sound leaves it `suspended` (or `interrupted`, on an iPhone) and it stays silent until resumed. The music used to
 *  resume it on its beat; with no music, every sound and every touch does. */
export function wake(ctx: BaseAudioContext): void {
  const state = ctx.state as string;
  if (state === 'running' || state === 'closed') return;
  try { void (ctx as AudioContext).resume?.().catch(() => { /* not allowed yet: the next touch tries again */ }); } catch { /* fine */ }
}

/** Is the browser holding this page's sound back because nobody has touched it yet? (One that allows sound anyway, or a
 *  context asleep after a touch, is not held: `wake` brings that one back.) */
export function heldBack(ctx: Pick<BaseAudioContext, 'state'>, touched: boolean | undefined = typeof navigator === 'undefined' ? undefined : navigator.userActivation?.hasBeenActive): boolean {
  return ctx.state === 'suspended' && !touched;
}

/** Resume on every touch, key, return to the tab and change of state, for as long as the page lives. */
export function keepAwake(ctx: BaseAudioContext, on: Pick<Document, 'addEventListener' | 'visibilityState'> = document): void {
  const nudge = () => { if (on.visibilityState !== 'hidden') wake(ctx); };
  for (const type of ['pointerdown', 'touchend', 'keydown', 'visibilitychange']) on.addEventListener(type, nudge, { capture: true, passive: true });
  try { ctx.addEventListener('statechange', nudge); } catch { /* an old browser: the touches still do it */ }
}

/** How much of each instrument goes into the room (a bell rings into it, a drum mostly doesn't). */
const SEND: Record<Voice, number> = { chime: 0.26, mallet: 0.16, pluck: 0.12, brass: 0.24, drum: 0.14, air: 0.2, tin: 0.14 };

// A send is a gain into the room; notes share one per amount (in twentieths), made once per room, so a
// note's own reverb costs it no node.
const sends = new WeakMap<AudioNode, Map<number, GainNode>>();
function sendBus(r: Rig<BaseAudioContext>, amount: number): GainNode | null {
  const step = Math.round(Math.max(0, Math.min(1.5, amount)) * 20) / 20;
  if (!step) return null;
  let m = sends.get(r.wet);
  if (!m) sends.set(r.wet, (m = new Map()));
  let g = m.get(step);
  if (!g) { g = r.ctx.createGain(); g.gain.value = step; g.connect(r.wet); m.set(step, g); }
  return g;
}

// ---- the instruments ----------------------------------------------------------------------------------
/** What a sound is being built into: where its envelopes go, and every node it made (to let go of after). */
interface Build {
  ctx: BaseAudioContext; noise: AudioBuffer; rand: () => number;
  to: AudioNode[];
  nodes: AudioNode[]; srcs: AudioScheduledSourceNode[]; gains: GainNode[];
  last: AudioScheduledSourceNode | null; end: number;
}

function own<T extends AudioNode>(r: Build, n: T): T { r.nodes.push(n); return n; }
function source(r: Build, s: AudioScheduledSourceNode, stopAt: number): void {
  r.srcs.push(s);
  if (stopAt >= r.end) { r.end = stopAt; r.last = s; }
}
function filter(r: Build, type: BiquadFilterType, f: number, q: number): BiquadFilterNode {
  const b = own(r, r.ctx.createBiquadFilter()); b.type = type; b.frequency.value = f; b.Q.value = q;
  return b;
}
/** A gain that swells to `peak` in `attack` s and dies away by `t + len`, into the note's place. */
function env(r: Build, t: number, len: number, peak: number, attack = 0.003): GainNode {
  const g = own(r, r.ctx.createGain()); r.gains.push(g);
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t + attack);
  g.gain.exponentialRampToValueAtTime(0.0001, t + Math.max(len, attack + 0.02));
  for (const d of r.to) g.connect(d);
  return g;
}
function osc(r: Build, type: OscillatorType, f: number, t: number, len: number, to: AudioNode | AudioParam, detune = 0): OscillatorNode {
  const o = own(r, r.ctx.createOscillator());
  o.type = type; o.frequency.setValueAtTime(f, t); o.detune.setValueAtTime(detune, t);
  o.connect(to as AudioNode); o.start(t);
  const end = t + len + 0.05;
  o.stop(end); source(r, o, end);
  return o;
}
/** One sine (or triangle) partial with its own envelope; one too high to hear, or too quiet to matter, is left out. */
function partial(r: Build, type: OscillatorType, f: number, t: number, len: number, peak: number, attack = 0.003, detune = 0): void {
  if (f >= 15000 || peak < 0.015) return;
  osc(r, type, f, t, len, env(r, t, len, peak, attack), detune);
}
function hiss(r: Build, t: number, len: number): AudioBufferSourceNode {
  const s = own(r, r.ctx.createBufferSource());
  s.buffer = r.noise; s.loop = true; s.start(t, r.rand() * 0.5);
  const end = t + len + 0.05;
  s.stop(end); source(r, s, end);
  return s;
}

type Play = (r: Build, f: number, t: number, len: number, level: number, o: NoteOpts) => void;

const BUILD: Record<Voice, Play> = {
  // a small bell: the partials a bell has (not a neat harmonic stack), the high ones dying first; a long one
  // also gets a glassy strike and a shimmer (a second fundamental a few cents off, slower to speak and to die)
  chime(r, f, t, len, L, o) {
    partial(r, 'sine', f, t, len, 0.3 * L, 0.003);
    if (o.lite) return;
    partial(r, 'sine', f * 2.76, t, len * 0.55, 0.126 * L, 0.002);
    if (len >= 0.5) {
      partial(r, 'sine', f * 5.4, t, len * 0.3, 0.066 * L, 0.0015);
      partial(r, 'sine', f * 8.93, t, 0.035, 0.05 * L, 0.001);
    }
    if (len >= 0.8) partial(r, 'sine', f, t, len * 1.35, 0.06 * L, 0.05, 6);
  },
  // a wooden bar: the note, the knock of the stick, the bar's second mode two octaves up, and on a longer
  // note the tube under the bar, which speaks a moment later and rings on after
  mallet(r, f, t, len, L, o) {
    partial(r, 'sine', f, t, len, 0.42 * L, 0.002);
    if (o.lite) return;
    partial(r, 'sine', f * 9.2, t, 0.025, 0.05 * L, 0.001);
    if (len >= 0.1) partial(r, 'sine', f * 4, t, len * 0.25, 0.12 * L, 0.0015);
    if (len >= 0.25) partial(r, 'sine', f, t, len * 1.25, 0.08 * L, 0.015, 4);
  },
  // a plucked string: bright at first, mellowing as it rings; a long one is a pair of strings a hair apart
  pluck(r, f, t, len, L, o) {
    const lp = filter(r, 'lowpass', Math.min(f * 9, 9000), 2);
    lp.frequency.setValueAtTime(Math.min(f * 9, 9000), t); lp.frequency.exponentialRampToValueAtTime(Math.max(60, f * 1.6), t + len);
    const pair = len >= 0.5 && !o.lite;
    lp.connect(env(r, t, len, (pair ? 0.42 : 0.5) * L, 0.003));
    osc(r, 'sawtooth', f, t, len, lp); osc(r, 'triangle', f * 0.5, t, len, lp);
    if (pair) osc(r, 'sawtooth', f, t, len, lp, 9);
  },
  // a brass section: three players a few cents apart (or on the notes of a chord) behind one filter that
  // swells open as they speak; each scoops up into the note, a run is tongued, a held note falls off at
  // the end, and a long one gets vibrato
  brass(r, f, t, len, L, o) {
    const tones = o.lite ? [f] : (o.chord ?? [1, 1, 1]).slice(0, 3).map((k) => f * k);
    const steps = o.steps ?? [];
    const top = Math.max(...tones);
    const lp = filter(r, 'lowpass', top * 1.2, 1.1);
    const speak = Math.min(0.09, len * 0.45);
    lp.frequency.setValueAtTime(top * 1.2, t);
    lp.frequency.linearRampToValueAtTime(Math.min(top * 5.5, 7000), t + speak);
    lp.frequency.linearRampToValueAtTime(Math.min(top * 2.6, 7000), t + len);
    lp.frequency.linearRampToValueAtTime(top * 1.3, t + len + 0.07);
    const g = own(r, r.ctx.createGain()); r.gains.push(g);
    for (const d of r.to) g.connect(d);
    const peak = (tones.length === 1 ? 0.26 : tones.length === 2 ? 0.22 : 0.2) * L;
    const rise = Math.min(0.035, len * 0.3);
    g.gain.setValueAtTime(0.0001, t); g.gain.linearRampToValueAtTime(peak, t + rise);
    let held = t + rise;
    for (const [at] of steps) {
      const ts = t + at;
      g.gain.setValueAtTime(peak, ts - 0.03); g.gain.linearRampToValueAtTime(peak * 0.4, ts); g.gain.linearRampToValueAtTime(peak, ts + 0.025);
      held = ts + 0.025;
    }
    g.gain.setValueAtTime(peak, Math.max(t + len * 0.75, held + 0.005)); g.gain.exponentialRampToValueAtTime(0.0001, t + len + 0.07);
    lp.connect(g);
    const end = len + 0.08;
    const falls = len >= 0.35 && !o.lite;
    const spread = tones.length === 1 ? [0] : [-8, 0, 7];
    const players = tones.map((tf, i) => {
      const p = osc(r, 'sawtooth', tf, t, end, lp);
      const d = spread[i];
      p.detune.setValueAtTime(d - 22, t); p.detune.linearRampToValueAtTime(d, t + 0.045);
      for (const [at, k] of steps) p.frequency.setValueAtTime(tf * k, t + at);
      if (falls) { p.detune.setValueAtTime(d, t + len - 0.03); p.detune.linearRampToValueAtTime(d - 30, t + len + 0.07); }
      return p;
    });
    if (len > 0.6 && f >= 120 && !o.lite) {
      const depth = own(r, r.ctx.createGain());
      depth.gain.setValueAtTime(0, t); depth.gain.linearRampToValueAtTime(7, t + 0.3);      // cents, coming in as the note holds
      osc(r, 'sine', 5.2, t, len, depth);
      players.forEach((p) => depth.connect(p.detune));
    }
  },
  // a soft drum: a tone that drops as it lands and the slap of the beater (the room does the rest);
  // a roll is low noise beaten fast, swelling
  drum(r, f, t, len, L, o) {
    if (o.roll) {
      const lp = filter(r, 'lowpass', f * 4, 0.9);
      const beat = own(r, r.ctx.createGain()); beat.gain.value = 0.5;
      hiss(r, t, len).connect(lp); lp.connect(beat).connect(env(r, t, len, 0.5 * L, len * 0.6));
      const depth = own(r, r.ctx.createGain()); depth.gain.value = 0.5;
      osc(r, 'sine', 19, t, len, depth); depth.connect(beat.gain);
      return;
    }
    const body = osc(r, 'sine', f * 2.4, t, len, env(r, t, len, 0.7 * L, 0.002));
    body.frequency.exponentialRampToValueAtTime(f, t + 0.06);
    if (o.lite) return;
    const bp = filter(r, 'bandpass', 2400, 0.7);
    hiss(r, t, 0.018).connect(bp); bp.connect(env(r, t, 0.018, 0.22 * L, 0.001));
  },
  // air: a band of noise sweeping down (something going past) or up (a swell); a long one has a second,
  // narrower band above it, a whistle in the wind
  air(r, f, t, len, L, o) {
    const [from, to] = o.up ? [f * 0.45, f * 2.2] : [f * 2.2, f * 0.45];
    const src = hiss(r, t, len);
    const bp = filter(r, 'bandpass', Math.max(80, from), 1.1);
    bp.frequency.setValueAtTime(Math.max(80, from), t); bp.frequency.exponentialRampToValueAtTime(Math.max(80, to), t + len);
    src.connect(bp); bp.connect(env(r, t, len, 0.5 * L, len * (o.up ? 0.7 : 0.3)));
    if (len >= 0.3 && !o.lite) {
      const hi = filter(r, 'bandpass', Math.min(from * 2, 12000), 3);
      hi.frequency.setValueAtTime(Math.min(from * 2, 12000), t); hi.frequency.exponentialRampToValueAtTime(Math.min(Math.max(160, to * 2), 12000), t + len);
      src.connect(hi); hi.connect(env(r, t, len * 0.8, 0.16 * L, len * 0.4));
    }
  },
  // struck tin: the note, and a ring (one sine times another: sum and difference tones that agree with
  // nothing, as tin's don't), and on a full hit the tick of the strike
  tin(r, f, t, len, L, o) {
    partial(r, 'triangle', f, t, len, 0.22 * L, 0.001);
    if (len <= 0.06 || f * 2.33 >= 15000) return;
    const ring = own(r, r.ctx.createGain()); ring.gain.value = 0;
    ring.connect(env(r, t, len * 0.8, 0.3 * L, 0.001));
    osc(r, 'sine', f * 2.33, t, len, ring);
    osc(r, 'sine', f * 0.71, t, len, ring.gain);
    if (o.lite || len < 0.1) return;
    const hp = filter(r, 'highpass', 3500, 0.7);
    hiss(r, t, 0.025).connect(hp); hp.connect(env(r, t, 0.025, 0.2 * L, 0.001));
  },
};

function newBuild(ctx: BaseAudioContext, noise: AudioBuffer, rand: () => number): Build {
  return { ctx, noise, rand, to: [], nodes: [], srcs: [], gains: [], last: null, end: 0 };
}
/** When the last of its sources has stopped, everything a sound made is let go of. */
function finish(r: Build): void {
  const free = () => { for (const n of r.nodes) { try { n.disconnect(); } catch { /* already gone */ } } };
  if (r.last) r.last.onended = free; else free();
}
const canPan = (ctx: BaseAudioContext) => typeof (ctx as { createStereoPanner?: unknown }).createStereoPanner === 'function';
/** A place in the stereo picture, feeding the output and the room. */
function place(r: Build, rig: Rig<BaseAudioContext>, pan: number, send: number): AudioNode[] {
  const bus = sendBus(rig, send);
  if (!canPan(r.ctx)) return bus ? [rig.out, bus] : [rig.out];
  const p = own(r, r.ctx.createStereoPanner());
  p.pan.value = Math.max(-1, Math.min(1, pan));
  p.connect(rig.out); if (bus) p.connect(bus);
  return [p];
}

/** The instruments on their own (the music plays them): one note into a rig, let go of when it ends. */
export const VOICES = Object.fromEntries((Object.keys(BUILD) as Voice[]).map((v) => [v,
  (rig: Rig<BaseAudioContext>, f: number, t: number, len: number, level: number, opts: NoteOpts = {}) => {
    const r = newBuild(rig.ctx, rig.noise, random);
    r.to = opts.pan ? place(r, rig, opts.pan, opts.send ?? SEND[v]) : [rig.out, ...[sendBus(rig, opts.send ?? SEND[v])].filter((b): b is GainNode => !!b)];
    BUILD[v](r, f, t, len, level, opts);
    finish(r);
  }])) as Record<Voice, (rig: Rig<BaseAudioContext>, f: number, t: number, len: number, level: number, opts?: NoteOpts) => void>;

// ---- a cue, played --------------------------------------------------------------------------------------
/** The effects a touch over the instruments as the music plays them (a longer room spreads a cue thinner). */
const CUE_GAIN = 1.15;

/** A cue that is sounding: when, how many notes, and its envelopes and sources (to fade it out early). */
export interface Sounding { start: number; end: number; voices: number; nodes: number; gains: GainNode[]; srcs: AudioScheduledSourceNode[] }

/** Play a cue into any context at `at` (s, its own clock): the live one, or an offline one to be measured.
 *  Notes in one place share a panner and a room send (the loudest one's), which keeps a cue to a few dozen nodes. */
export function renderCue(ctx: BaseAudioContext, cue: Cue, pitch = 1, at = ctx.currentTime, rand: () => number = random, level = 1): Sounding {
  const gain = Math.max(0, Math.min(1, level));
  const rig = rigFor(ctx);
  const v = variation(rand);
  const t0 = at + v.delay;
  const r = newBuild(ctx, rig.noise, rand);
  const notes = cueNotes(cue, pitch * v.ratio);
  const key = (n: Note) => Math.round((n[5]?.pan ?? 0) * 100) / 100;
  const sendOf = new Map<number, number>();
  for (const n of notes) sendOf.set(key(n), Math.max(sendOf.get(key(n)) ?? 0, n[5]?.send ?? SEND[n[0]]));
  const places = new Map<number, AudioNode[]>();
  for (const [k, send] of sendOf) places.set(k, place(r, rig, k + v.pan, send));
  for (const n of notes) {
    const [voice, f, nat, len, level, opts] = n;
    r.to = places.get(key(n))!;
    BUILD[voice](r, f, t0 + nat, len, (level ?? 1) * v.gain * CUE_GAIN * gain, opts ?? {});
  }
  finish(r);
  return { start: t0, end: r.end, voices: notes.length, nodes: r.nodes.length, gains: r.gains, srcs: r.srcs };
}

/** How many notes may sound at once (a busy TV: blows, bells and ticks over each other). */
export const MAX_VOICES = 32;

/** Which sounding cues to cut so `need` more notes fit under `cap`: the oldest first. Ones already over are dropped. */
export function toCut<S extends { start: number; end: number; voices: number }>(live: readonly S[], now: number, need: number, cap = MAX_VOICES): { keep: S[]; cut: S[] } {
  const keep = live.filter((s) => s.end > now).sort((a, b) => a.start - b.start);
  const cut: S[] = [];
  let n = keep.reduce((sum, s) => sum + s.voices, 0);
  while (keep.length && n + need > cap) { const s = keep.shift()!; cut.push(s); n -= s.voices; }
  return { keep, cut };
}

/** Fade a cue out at once (a quick fade, not a click) and stop its sources; the ones not yet begun never will. */
function silence(ctx: BaseAudioContext, s: Sounding): void {
  const now = ctx.currentTime;
  for (const g of s.gains) {
    try {
      const p = g.gain as AudioParam & { cancelAndHoldAtTime?: (t: number) => AudioParam };
      if (p.cancelAndHoldAtTime) p.cancelAndHoldAtTime(now); else { p.cancelScheduledValues(now); p.setValueAtTime(p.value, now); }
      p.setTargetAtTime(0, now, 0.012);
    } catch { /* fine */ }
  }
  for (const src of s.srcs) { try { src.stop(now + 0.08); } catch { /* fine */ } }
  s.end = Math.min(s.end, now + 0.08);
}

const sounding = new WeakMap<BaseAudioContext, Sounding[]>();
/** Play a cue now under the voice cap (`level`: 1 is full, less is softer: a phone beside the shared screen). */
export function playOn(ctx: BaseAudioContext, cue: Cue, pitch = 1, rand: () => number = random, level = 1): Sounding {
  const now = ctx.currentTime;
  const { keep, cut } = toCut(sounding.get(ctx) ?? [], now, cueNotes(cue).length);
  for (const s of cut) silence(ctx, s);
  const s = renderCue(ctx, cue, pitch, now + 0.005, rand, level);
  keep.push(s);
  sounding.set(ctx, keep);
  return s;
}

/** `pitch` multiplies every note (a run of ringers climbs); `level` (0 to 1) plays it softer. */
export function play(cue: Cue, pitch = 1, level = 1): void {
  if (muted() || typeof window === 'undefined') return;
  try {
    const r = getRig();
    if (!r) return;
    wake(r.ctx);
    if (heldBack(r.ctx)) return;                       // (or they would all sound together at the first touch)
    playOn(r.ctx, cue, pitch, random, level);
  } catch { /* no sound is fine */ }
}

// ---- a recorded sound, played ----------------------------------------------------------------------------
/** How many notes a recording counts as under the voice cap (it is one source, but it fills the room like a cue). */
export const SAMPLE_VOICES = 4;
/** A recording's dry level into the rig, so it sits beside the synth cues (files are normalised by tools/sound/import.mjs). */
export const SAMPLE_GAIN = 0.9;
/** How much of a recording goes into the room: a touch, so it belongs to the same space as the cues. */
export const SAMPLE_SEND = 0.08;

/** Play a decoded recording now under the voice cap. `pitch` is its playback rate (kept within an octave),
 *  `level` (0 to 1) plays it softer; the same small variation as a cue, so a repeat never sounds stamped. */
export function playSampleOn(ctx: BaseAudioContext, buffer: AudioBuffer, pitch = 1, rand: () => number = random, level = 1): Sounding {
  const now = ctx.currentTime;
  const { keep, cut } = toCut(sounding.get(ctx) ?? [], now, SAMPLE_VOICES);
  for (const s of cut) silence(ctx, s);
  const rig = rigFor(ctx);
  const v = variation(rand);
  const t0 = now + 0.005 + v.delay;
  const r = newBuild(ctx, rig.noise, rand);
  const rate = Math.max(0.5, Math.min(2, pitch * v.ratio));
  const g = own(r, ctx.createGain()); r.gains.push(g);
  g.gain.value = Math.max(0, Math.min(1, level)) * v.gain * SAMPLE_GAIN;
  const s = own(r, ctx.createBufferSource());
  s.buffer = buffer;
  s.playbackRate.value = rate;
  s.connect(g);
  for (const to of place(r, rig, v.pan, SAMPLE_SEND)) g.connect(to);
  const end = t0 + buffer.duration / rate;
  source(r, s, end);
  s.start(t0);
  finish(r);
  const out: Sounding = { start: t0, end: r.end, voices: SAMPLE_VOICES, nodes: r.nodes.length, gains: r.gains, srcs: r.srcs };
  keep.push(out);
  sounding.set(ctx, keep);
  return out;
}

/** A short buzz on phones that can (Android; iPhones ignore it). */
export function buzz(pattern: number | number[]): void {
  try { navigator.vibrate?.(pattern); } catch { /* fine */ }
}
