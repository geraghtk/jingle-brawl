// Ring Toss's effects, drawn: one canvas over the scene, one loop. The snow always falls; a ringer's burst, a miss's
// dust and shards and a full set's confetti play from the moment this screen first has them. The scene's SVG under
// it keeps the things that stay (the reindeer, the rings, the words), so a frame of effects repaints this canvas only:
// with eight people throwing there used to be over two hundred separately animated pieces in the SVG, and a slow
// screen (a TV's browser) restyled and repainted the whole scene for each of them.
import { useEffect, useRef } from 'react';
import { BURST_MS, burstAt, CONFETTI_MS, confettiAt, flakeAt, flakes, flightAt, H, papers, PUFF_MS, puffAt, shade, shards, W } from './fx';
import type { RingThrow } from '../../core/minigames/ringtoss/view';
import type { Mark } from './fx';

export interface FxBurst { key: string; at: { sx: number; sy: number; k: number }; color: string }
export interface FxPuff { key: string; sx: number; sy: number; r: number; color: string }
export interface FxConfetti { key: string; seed: number }

/** A screen's pixels are drawn at most this dense: effects are soft, and a 4K TV has a slow browser. */
const MAX_DENSITY = 1.5;

function draw(c: CanvasRenderingContext2D, marks: Mark[]) {
  for (const m of marks) {
    if (m.alpha <= 0.01) continue;
    c.globalAlpha = Math.min(1, m.alpha);
    if (m.kind === 'dot') {
      c.fillStyle = '#fff'; c.strokeStyle = 'rgba(120, 150, 190, .55)'; c.lineWidth = 1;
      c.beginPath(); c.arc(m.x, m.y, m.r, 0, Math.PI * 2); c.fill(); c.stroke();
    } else if (m.kind === 'glow') {
      const g = c.createRadialGradient(m.x, m.y, 0, m.x, m.y, m.r);
      if (m.tint === 'flash') { g.addColorStop(0, 'rgba(255,255,255,1)'); g.addColorStop(0.4, 'rgba(255,246,200,.85)'); g.addColorStop(1, 'rgba(255,246,200,0)'); }
      else { g.addColorStop(0, 'rgba(142,157,179,.95)'); g.addColorStop(0.5, 'rgba(169,182,200,.8)'); g.addColorStop(1, 'rgba(201,210,222,0)'); }
      c.fillStyle = g;
      c.beginPath(); c.arc(m.x, m.y, m.r, 0, Math.PI * 2); c.fill();
    } else if (m.kind === 'poly') {
      c.save();
      c.translate(m.x, m.y); c.rotate(m.rot); c.scale(m.sx, m.sy);
      c.beginPath(); c.moveTo(m.pts[0], m.pts[1]);
      for (let i = 2; i < m.pts.length; i += 2) c.lineTo(m.pts[i], m.pts[i + 1]);
      c.closePath();
      c.fillStyle = m.fill; c.fill();
      if (m.line) { c.strokeStyle = m.stroke; c.lineWidth = m.line; c.lineJoin = 'round'; c.stroke(); }
      c.restore();
    } else if (m.kind === 'ring') {
      c.save();
      c.translate(m.x, m.y); c.rotate(m.rot);
      if (!m.flat) {
        // (the soft shadow a ring in the air has always had: a darker copy a shade lower)
        c.globalAlpha = Math.min(1, m.alpha) * 0.44; c.strokeStyle = '#283555'; c.lineWidth = m.line;
        c.beginPath(); c.ellipse(0, 2, m.rx, Math.max(0.5, m.ry), 0, 0, Math.PI * 2); c.stroke();
        c.globalAlpha = Math.min(1, m.alpha);
        const g = c.createLinearGradient(0, -m.ry - m.line / 2, 0, m.ry + m.line / 2);
        g.addColorStop(0, shade(m.color, 0.45)); g.addColorStop(0.45, m.color); g.addColorStop(1, shade(m.color, -0.45));
        c.strokeStyle = g;
      } else c.strokeStyle = m.color;
      c.lineWidth = m.line;
      c.beginPath(); c.ellipse(0, 0, m.rx, Math.max(0.5, m.ry), 0, 0, Math.PI * 2); c.stroke();
      c.restore();
    } else if (m.kind === 'oval') {
      c.fillStyle = m.fill;
      c.beginPath(); c.ellipse(m.x, m.y, Math.max(0.5, m.rx), Math.max(0.5, m.ry), 0, 0, Math.PI * 2); c.fill();
    } else {
      c.save();
      c.translate(m.x, m.y); c.rotate(m.rot); c.scale(1, m.sy);
      c.fillStyle = m.fill; c.fillRect(-m.w / 2, -m.h / 2, m.w, m.h);
      c.restore();
    }
  }
  c.globalAlpha = 1;
}

/** The rings in the air, as the scene has them this render: the loop draws them every frame from here. */
export interface FxFlights {
  throws: RingThrow[];
  startOf: (t: RingThrow) => number;
  /** A ringer's flight ends on its peg's tip: where (x, z) and how high. */
  ends: Map<number, { x: number; z: number; h: number }>;
  colorOf: (t: { pid: string }) => string;
  /** The room's time now (a clock that stands still, in a pause or a demonstration, stands still here too). */
  clock: () => number;
}

/** `layer`: 'back' lies under the reindeer (the far snow, and a ring once it is past the reindeer); 'front' over
 *  everything that stays (the near snow, a ring on its way with its trail and shadow, and the effects). */
export function FxCanvas({ bursts = [], puffs = [], confetti = [], flights, layer = 'front' }: { bursts?: FxBurst[]; puffs?: FxPuff[]; confetti?: FxConfetti[]; flights: FxFlights; layer?: 'front' | 'back' }) {
  const live = useRef(flights);
  live.current = flights;                 // (the frame loop outlives renders: it reads this render's rings and starts)
  const canvas = useRef<HTMLCanvasElement>(null);
  // what is playing: each effect from the moment this screen first had it, until it has run its time
  const playing = useRef(new Map<string, { from: number; ms: number; marks: (ms: number) => Mark[] }>());
  const seen = useRef(new Set<string>());
  const counts = useRef({ bursts: 0, puffs: 0, confetti: 0 });
  const add = (key: string, ms: number, marks: (ms: number) => Mark[], what: 'bursts' | 'puffs' | 'confetti') => {
    if (seen.current.has(key)) return;
    seen.current.add(key);
    playing.current.set(key, { from: performance.now(), ms, marks });
    counts.current[what]++;
  };
  for (const b of bursts) add(`b${b.key}`, BURST_MS, (ms) => burstAt(b.at, b.color, ms), 'bursts');
  for (const p of puffs) { const bits = seen.current.has(`p${p.key}`) ? [] : shards(p.sx, p.sy, p.r, p.color); add(`p${p.key}`, PUFF_MS, (ms) => puffAt(p.sx, p.sy, p.r, bits, ms), 'puffs'); }
  for (const f of confetti) { const lot = seen.current.has(`c${f.key}`) ? [] : papers(f.seed); add(`c${f.key}`, CONFETTI_MS, (ms) => confettiAt(lot, ms), 'confetti'); }

  useEffect(() => {
    const el = canvas.current;
    const c = el?.getContext('2d');
    if (!el || !c) return;
    const snow = flakes(layer === 'back' ? 'far' : 'near'), t0 = performance.now();
    let raf = 0, cw = 0, ch = 0, density = 1, told = '';
    const fit = () => {
      const r = el.getBoundingClientRect();
      density = Math.min(window.devicePixelRatio || 1, MAX_DENSITY);
      cw = Math.max(1, Math.round(r.width * density)); ch = Math.max(1, Math.round(r.height * density));
      if (el.width !== cw || el.height !== ch) { el.width = cw; el.height = ch; }
    };
    fit();
    const watch = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(fit);
    watch?.observe(el);
    const frame = (now: number) => {
      // the scene's own units, placed as the SVG under it places them (the whole scene shown, centred)
      const k = Math.min(cw / W, ch / H);
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.clearRect(0, 0, cw, ch);
      c.setTransform(k, 0, 0, k, (cw - W * k) / 2, (ch - H * k) / 2);
      c.save();
      c.beginPath(); c.rect(0, 0, W, H); c.clip();
      const t = (now - t0) / 1000;
      // the rings in the air: under the snow, on whichever side of the reindeer they are
      const { throws, startOf, ends, colorOf, clock } = live.current, at = clock(), seen: { n: number; y: number; behind: boolean }[] = [];
      for (const th of throws) {
        const f = flightAt(th, at - startOf(th), ends.get(th.n) ?? { x: th.x, z: th.z, h: 0 }, colorOf(th));
        seen.push({ n: th.n, y: f.y, behind: f.behind });
        if (f.behind === (layer === 'back')) draw(c, f.marks);
      }
      (el as HTMLCanvasElement & { flights?: unknown }).flights = seen;   // (for whoever checks the scene: read, never styled)
      draw(c, snow.map((f) => flakeAt(f, t)));
      for (const [key, e] of playing.current) {
        const ms = now - e.from;
        if (ms >= e.ms) { playing.current.delete(key); continue; }
        draw(c, e.marks(ms));
      }
      c.restore();
      // (for whoever checks the scene: how many of each have played; written only when one starts, never every frame)
      const tally = `${counts.current.bursts}|${counts.current.puffs}|${counts.current.confetti}`;
      if (tally !== told) { told = tally; el.dataset.bursts = String(counts.current.bursts); el.dataset.puffs = String(counts.current.puffs); el.dataset.confetti = String(counts.current.confetti); }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); watch?.disconnect(); };
  }, []);
  return <canvas ref={canvas} className={`rt-fx ${layer}`} aria-hidden data-testid={layer === 'back' ? 'ringtoss-fx-back' : 'ringtoss-fx'} />;
}
