// The sound check (a dev page, npm run dev, then /sound-check.html): every cue, the old one beside the new,
// one at a time or five fast (the way a run of ringers or a boxing match plays them). Also the offline
// renderer's way in: tools/sound/render.mjs calls `window.__soundcheck.render` and measures what comes back.
// /sound-check.html#takes is the other view: every moment of the party and the games (ui/sfx.ts), the sound it
// makes today beside the recorded takes tools/sound/import.mjs made (web/public/sfx/takes/takes.json), with a
// pick per moment, copied out as a list (nothing is stored: copy the list before leaving the page).
import '../ui/frost.css';
import './soundcheck.css';
import { CUE_NAMES, getRig, muted, play, playSampleOn, renderCue, setMuted } from '../ui/sound';
import { MOMENT_IDS, MOMENTS } from '../ui/sfx';
import type { MomentId } from '../ui/sfx';
import type { Cue } from '../ui/sound';
import { play as playOld, renderOldCue } from './oldSound';
import type { Cue as OldCue } from './oldSound';

/** Cues that are new since the old set: they have no "Old" to compare with. */
const NEW_ONLY = new Set<Cue>(['peg', 'land']);
const old = (cue: Cue): OldCue | null => (NEW_ONLY.has(cue) ? null : (cue as OldCue));

/** Where each cue is heard in the game, so the listener knows what it has to do. */
const WHAT: Record<Cue, string> = {
  jump: 'The Gremlin hops to you; a robot jumps a gap',
  right: 'A right answer; a tower built; a robot saved',
  wrong: 'A wrong answer; a stumble; a toy stolen',
  pass: 'The Gremlin passed on; a snowball thrown',
  doom: 'The Gremlin goes berserk; a knockout',
  tick: 'A countdown, once a second; a robot step',
  fanfare: 'A win',
  ding: 'A ringer (climbs with a streak); a toy delivered',
  thud: 'A miss in the snow; a blow lands (in bursts)',
  go: 'A game starts',
  horn: 'Time is up',
  clank: 'Tin on tin: a punch connects (in bursts)',
  bell: 'The ring bell; overtime',
  whoosh: 'A punch through the air; a dodge',
  peg: 'The duel wheel: a peg flicks the pointer (many a second, lower as it slows)',
  land: 'The duel wheel lands on a game',
};

let pitch = 1;
const root = document.getElementById('root')!;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]): HTMLElementTagNameMap[K] {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

/** Five in a row, 150 ms apart; a ding climbs as a streak does. */
function fast(cue: Cue, which: 'old' | 'new') {
  for (let i = 0; i < 5; i++) {
    const p = cue === 'ding' ? pitch * (1 + i * 0.12) : pitch;
    const was = old(cue);
    setTimeout(() => (which === 'new' ? play(cue, p) : was && playOld(was, p)), i * 150);
  }
}

/** The pegs as a spin plays them: fast at first, slowing, falling in pitch, then the landing. */
function pegRun() {
  let t = 0;
  for (let i = 0; i < 26; i++) {
    const gap = 72 + i * i * 0.9;
    t += gap;
    const p = pitch * (0.82 + 0.3 * Math.max(0, 1 - i / 26));
    setTimeout(() => play('peg', p), t);
  }
  setTimeout(() => play('land', pitch), t + 420);
}

function render() {
  if (location.hash === '#takes') { void renderTakes(); return; }
  const pitchOut = el('span', { className: 'sc-pitch', textContent: pitch.toFixed(2) });
  const slider = el('input', { type: 'range', min: '0.5', max: '2', step: '0.01', value: String(pitch) });
  slider.addEventListener('input', () => { pitch = Number(slider.value); pitchOut.textContent = pitch.toFixed(2); });
  const bar = el('div', { className: 'sc-bar' }, el('label', {}, 'Pitch', slider, pitchOut));
  if (muted()) {
    const unmute = el('button', { type: 'button', textContent: 'Unmute' });
    unmute.addEventListener('click', () => { setMuted(false); root.replaceChildren(); render(); });
    bar.append(el('span', { className: 'sc-warn', textContent: 'Sound is muted on this device.' }), unmute);
  }
  const rows = el('ul', { className: 'sc-rows' });
  for (const cue of CUE_NAMES) {
    const button = (label: string, cls: string, go: () => void) => {
      const b = el('button', { type: 'button', className: cls, textContent: label });
      b.dataset.cue = cue;
      b.addEventListener('click', go);
      return b;
    };
    rows.append(el('li', { className: 'sc-row' },
      el('div', {}, el('span', { className: 'sc-name', textContent: cue }), el('span', { className: 'sc-what', textContent: WHAT[cue] })),
      el('div', { className: 'sc-buttons' }, ...(old(cue) ? [
        button('Old', 'sc-old', () => playOld(old(cue)!, pitch)),
        button('New', 'sc-new', () => play(cue, pitch)),
        button('Old x5 fast', 'sc-old', () => fast(cue, 'old')),
        button('New x5 fast', 'sc-new', () => fast(cue, 'new')),
      ] : cue === 'peg' ? [
        button('New', 'sc-new', () => play(cue, pitch)),
        button('A spin', 'sc-new', () => pegRun()),
      ] : [button('New', 'sc-new', () => play(cue, pitch))]))));
  }
  root.append(
    el('h1', { textContent: 'Sound check' }),
    el('p', { className: 'sc-lede', textContent: 'Every sound effect in the game. Old is how it sounded before the 2026-11-28 pass, New is now. Listen through the speakers of the shared screen and on a phone.' }),
    el('p', {}, el('a', { href: '#takes', textContent: 'Moments and recorded takes' })),
    bar, rows,
  );
}
window.addEventListener('hashchange', () => { root.replaceChildren(); render(); });
render();

// ---- the moments and their takes ----
interface TakeRow { moment: MomentId; take: string; file: string; from: string; licence: string; src: string; seconds: number; peak: number; rms: number }
const buffers = new Map<string, Promise<AudioBuffer>>();
function playFile(file: string, p = pitch) {
  const r = getRig();
  if (!r) return;
  if (r.ctx.state === 'suspended') void r.ctx.resume();
  if (!buffers.has(file)) buffers.set(file, fetch(`/sfx/${file}`).then((res) => res.arrayBuffer()).then((a) => r.ctx.decodeAudioData(a)));
  void buffers.get(file)!.then((b) => playSampleOn(r.ctx, b, p));
}
const today = (id: MomentId) => { for (const [cue, cp = 1, cl = 1, fixed] of MOMENTS[id].synth) play(cue, fixed ? cp : cp * pitch, cl); };

async function renderTakes() {
  let takes: TakeRow[] = [];
  try { const r = await fetch('/sfx/takes/takes.json'); if (r.ok) takes = await r.json(); } catch { /* none yet */ }
  const chosen: Record<string, string[]> = {};
  const out = el('textarea', { className: 'sc-out', readOnly: true, rows: 6 });
  const show = () => { out.value = JSON.stringify(chosen, null, 1); };
  const copy = el('button', { type: 'button', className: 'sc-new', textContent: 'Copy my picks' });
  copy.addEventListener('click', () => { show(); void navigator.clipboard?.writeText(out.value); copy.textContent = 'Copied'; });
  const rows = el('ul', { className: 'sc-rows' });
  let group = '';
  for (const id of MOMENT_IDS) {
    const g = id.split('.')[0];
    if (g !== group) { group = g; rows.append(el('li', { className: 'sc-group', textContent: g })); }
    const mine = takes.filter((t) => t.moment === id);
    const btns: HTMLElement[] = [];
    if (MOMENTS[id].synth.length) { const b = el('button', { type: 'button', className: 'sc-old', textContent: 'Today' }); b.addEventListener('click', () => today(id)); btns.push(b); }
    for (const t of mine) {
      const b = el('button', { type: 'button', className: 'sc-new', textContent: t.take.toUpperCase(), title: `${t.src}\n${t.seconds} s, peak ${t.peak} dB, rms ${t.rms} dB, ${t.licence}` });
      b.addEventListener('click', () => playFile(t.file));
      const box = el('input', { type: 'checkbox', checked: (chosen[id] ?? []).includes(t.take) });
      box.addEventListener('change', () => { const now = new Set(chosen[id] ?? []); if (box.checked) now.add(t.take); else now.delete(t.take); chosen[id] = [...now]; if (!now.size) delete chosen[id]; show(); });
      btns.push(el('label', { className: 'sc-take' }, b, box));
    }
    rows.append(el('li', { className: 'sc-row' },
      el('div', {}, el('span', { className: 'sc-name', textContent: id }), el('span', { className: 'sc-what', textContent: `${MOMENTS[id].where === 'tv' ? 'shared screen' : MOMENTS[id].where === 'phone' ? 'phone' : 'shared screen and phone'}${mine.length ? '' : ', no takes yet'}` })),
      el('div', { className: 'sc-buttons' }, ...btns)));
  }
  show();
  root.append(
    el('h1', { textContent: 'Moments and takes' }),
    el('p', { className: 'sc-lede', textContent: `Every moment that makes a sound. Today is what it plays now; A, B, C are recorded takes (${takes.length} made). Tick the ones you want: a moment may keep up to three, played in turn at random.` }),
    el('p', {}, el('a', { href: '#', textContent: 'Back to the cues' })),
    el('div', { className: 'sc-bar' }, el('label', {}, 'Pitch', (() => { const sl = el('input', { type: 'range', min: '0.5', max: '2', step: '0.01', value: String(pitch) }); sl.addEventListener('input', () => { pitch = Number(sl.value); }); return sl; })()), copy),
    rows, out,
  );
}

// ---- for tools/sound/render.mjs ----
function b64(a: Float32Array): string {
  const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
declare global { interface Window { __soundcheck?: unknown } }
window.__soundcheck = {
  cues: CUE_NAMES,
  /** One cue, old or new, rendered offline (no variation for the new one), as base64 float32 per channel. */
  async render(which: 'old' | 'new', cue: Cue, p = 1, seconds = 4.5, sampleRate = 48000) {
    const ctx = new OfflineAudioContext(2, Math.ceil(seconds * sampleRate), sampleRate);
    const was = old(cue);
    if (which === 'new' || !was) renderCue(ctx, cue, p, 0.005, () => 0.5); else renderOldCue(ctx, was, p, 0);
    const buf = await ctx.startRendering();
    return { sampleRate, channels: [b64(buf.getChannelData(0)), b64(buf.getChannelData(1))] };
  },
};
