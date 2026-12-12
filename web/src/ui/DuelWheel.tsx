// The duel wheel: every option a slice, spun to the one the room's spin landed on. The angle comes from the
// room's clock every frame (ui/wheelMotion.ts), so the shared screen and the phones turn together and stop
// together, and a screen that joins late is already where the others are. The slices, labels and pegs are
// drawn here (exact for any number of games, ui/wheelLayout.ts); the rim, the hub and the pointer are art
// (web/public/art/wheel), all in one SVG box, so nothing can drift from anything else at any size.
import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { SPIN_MS, WHEEL_HOLD_MS } from '../core/duelgame';
import type { WheelSpin } from '../core/duelgame';
import { hear } from './sfx';
import { CAP_R, INK, mix, PEG_R, PEG_SIZE, POINTER_TIP, RIM_R, ROOM_FALLBACK, SLICE_R, sliceColors, VIEW, wheelIcon, wheelLayout } from './wheelLayout';
import { finalAngle, pegsPassed, pointerPush, sliceAt, TILT_MAX, wheelAngle, wheelPhase, wheelSpeed } from './wheelMotion';
import type { WheelPhase } from './wheelMotion';
import './wheel.css';

export type { WheelPhase } from './wheelMotion';

/** Where the spin is on the room's clock: spinning, landed (held up so the room sees it), gone. Re-renders
 *  only at the two moments it changes (a timer to each), not every second. null: no spin. */
export function useWheelPhase(spunAt: number | null | undefined, offset: number): WheelPhase | null {
  const [, bump] = useState(0);
  const phase = spunAt == null ? null : wheelPhase(spunAt, Date.now() + offset);
  useEffect(() => {
    if (spunAt == null) return;
    const now = Date.now() + offset;
    const next = [spunAt + SPIN_MS, spunAt + SPIN_MS + WHEEL_HOLD_MS].find((at) => at > now);
    if (next == null) return;
    const id = setTimeout(() => bump((k) => k + 1), next - now + 4);
    return () => clearTimeout(id);
  }, [spunAt, offset, phase]);
  return phase;
}

/** The pointer's picture (256 px): its tip is at (132, 250), it swings from the top of its shaft. */
const PTR = { size: 36, tipX: 132 / 256, tipY: 250 / 256 };
const PTR_X = -PTR.size * PTR.tipX, PTR_Y = POINTER_TIP - PTR.size * PTR.tipY;
const PIVOT_Y = PTR_Y + PTR.size * 0.3;
const PEG_TICK_MS = 72;                       // never more than about 14 pegs a second are heard

const xy = (r: number, deg: number) => [r * Math.sin((deg * Math.PI) / 180), -r * Math.cos((deg * Math.PI) / 180)] as const;
const f2 = (v: number) => v.toFixed(2);
function wedge(a0: number, a1: number, r = SLICE_R): string {
  if (a1 - a0 >= 359.99) return `M0 ${-r} A${r} ${r} 0 1 1 0 ${r} A${r} ${r} 0 1 1 0 ${-r} Z`;
  const [x0, y0] = xy(r, a0), [x1, y1] = xy(r, a1);
  return `M0 0 L${f2(x0)} ${f2(y0)} A${r} ${r} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${f2(x1)} ${f2(y1)} Z`;
}
/** An arc for a line of type to sit on, centred on `mid`: clockwise, the letters' tops face out; turned over
 *  (anticlockwise), they face the hub, for a slice that rests in the lower half. */
function arcPath(r: number, mid: number, span: number, over = false): string {
  const [a, b] = over ? [mid + span / 2, mid - span / 2] : [mid - span / 2, mid + span / 2];
  const [x0, y0] = xy(r, a), [x1, y1] = xy(r, b);
  return `M${f2(x0)} ${f2(y0)} A${r} ${r} 0 ${span > 180 ? 1 : 0} ${over ? 0 : 1} ${f2(x1)} ${f2(y1)}`;
}
/** A picture that has not been saved yet falls back to the plain sticker rather than a hole. */
export const iconMissing = (e: { currentTarget: Element }) => {
  const el = e.currentTarget;
  if (el.getAttribute('data-fell')) return;
  el.setAttribute('data-fell', '1');
  if (el instanceof HTMLImageElement) el.src = ROOM_FALLBACK; else el.setAttribute('href', ROOM_FALLBACK);
};

export function DuelWheel({ spin, offset, size = 300, sound = 'off', minPx, iconsOnly = false }: {
  spin: WheelSpin; offset: number;
  /** How wide it is drawn (px); the shared screen sizes it in CSS, this is then its rough size, for the type's floor. */
  size?: number;
  /** The pegs and the landing: full on the shared screen, soft on a duellist's phone, none on the console. */
  sound?: 'full' | 'soft' | 'off';
  minPx?: number;
  /** Pictures only in the slices (a small wheel with many games): the result under it names the game. */
  iconsOnly?: boolean;
}) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '');
  const mountedAt = useRef(Date.now() + offset);
  const spunAt = typeof spin.spunAt === 'number' ? spin.spunAt : mountedAt.current;
  const n = spin.options.length;
  const names = spin.options.map((o) => o.name);
  const key = names.join('\n');
  const facts = useMemo(() => ({ n, index: spin.index, spunAt }), [n, spin.index, spunAt]);
  // laid out for where it will rest, so every name reads left to right once it stops
  const rest = useMemo(() => finalAngle(facts), [facts]);
  const layout = useMemo(() => wheelLayout(names, { px: size, minPx, rest, iconsOnly }), [key, size, minPx, rest, iconsOnly]); // eslint-disable-line react-hooks/exhaustive-deps
  const colors = useMemo(() => sliceColors(n), [n]);
  const phase = useWheelPhase(spunAt, offset) ?? 'spinning';
  const landed = phase !== 'spinning';
  const disc = useRef<SVGGElement>(null);
  const optionsRef = useRef(spin.options);
  optionsRef.current = spin.options;
  const pointer = useRef<SVGGElement>(null);
  const liveName = useRef<HTMLSpanElement>(null);
  const liveIcon = useRef<HTMLImageElement>(null);

  // the motion, outside React: the disc's angle and the pointer's flick, set on the elements every frame
  useEffect(() => {
    const level = sound === 'full' ? 1 : sound === 'soft' ? 0.35 : 0;
    const clock = () => Date.now() + offset;
    let raf = 0, kick = 0, heard = -1e9;
    let lastPeg = pegsPassed(wheelAngle(facts, clock()), facts.n);
    let lastT = clock() - facts.spunAt;
    let lastFrame = performance.now(), under = -1;
    const frame = () => {
      const now = clock(), wall = performance.now();
      const a = wheelAngle(facts, now);
      disc.current?.setAttribute('transform', `rotate(${a.toFixed(3)})`);
      kick *= Math.exp(-(wall - lastFrame) / 45);
      lastFrame = wall;
      const pegs = pegsPassed(a, facts.n);
      if (pegs > lastPeg) {
        kick = TILT_MAX * 0.8;
        if (level && wall - heard >= PEG_TICK_MS) {
          heard = wall;
          hear('party.wheelPeg', 0.82 + 0.3 * Math.min(1, wheelSpeed(facts, now) / 900), level);   // lower as it slows
        }
      }
      lastPeg = pegs;
      // while it spins, the pill under it names the slice under the pointer (only when that changes)
      const at = sliceAt(a, facts.n);
      if (at !== under && liveName.current) {
        under = at;
        const o = optionsRef.current[at];
        liveName.current.textContent = o?.name ?? '';
        if (liveIcon.current && o) { liveIcon.current.removeAttribute('data-fell'); liveIcon.current.src = wheelIcon(o); }
      }
      const tilt = Math.max(pointerPush(a, facts.n), kick);
      pointer.current?.setAttribute('transform', `rotate(${(-tilt).toFixed(2)} 0 ${PIVOT_Y.toFixed(2)})`);
      const t = now - facts.spunAt;
      if (level && lastT < SPIN_MS && t >= SPIN_MS) hear('party.wheelLand', 1, level);
      lastT = t;
      if (t < SPIN_MS + 300 || kick > 0.05) raf = requestAnimationFrame(frame);
    };
    frame();                                   // (at once: the pill names the slice from the first paint on)
    return () => cancelAnimationFrame(raf);
  }, [facts, offset, sound]);

  const winner = spin.options[spin.index] ?? spin.options[0];
  const fs = layout.fontSize;
  const ids = { grad: (k: number) => `${uid}g${k}`, light: `${uid}l`, shade: `${uid}s`, drop: `${uid}d`, arc: (i: number, j: number) => `${uid}a${i}-${j}` };
  const palette = [...new Set(colors)];
  const angle = wheelAngle(facts, Date.now() + offset);
  return (
    <div className={`duel-wheel ${landed ? 'landed' : 'spinning'}`} style={{ width: size }} data-testid="duel-wheel"
      data-state={landed ? 'landed' : 'spinning'} data-landed={landed ? winner?.name : undefined}>
      <svg viewBox={`${VIEW.x} ${VIEW.y} ${VIEW.w} ${VIEW.h}`} role="img" aria-label={landed ? `The wheel landed on ${winner?.name}` : 'The wheel is spinning'}>
        <defs>
          {palette.map((c) => (
            <radialGradient key={c} id={ids.grad(colors.indexOf(c))} gradientUnits="userSpaceOnUse" cx="0" cy="0" r={SLICE_R}>
              <stop offset="0" stopColor={mix(c, '#ffffff', 0.34)} />
              <stop offset="0.5" stopColor={mix(c, '#ffffff', 0.08)} />
              <stop offset="0.9" stopColor={c} />
              <stop offset="1" stopColor={mix(c, INK, 0.22)} />
            </radialGradient>
          ))}
          <radialGradient id={ids.light} gradientUnits="userSpaceOnUse" cx="-24" cy="-34" r={SLICE_R * 1.15}>
            <stop offset="0" stopColor="#fff" stopOpacity="0.3" />
            <stop offset="0.55" stopColor="#fff" stopOpacity="0.06" />
            <stop offset="1" stopColor="#fff" stopOpacity="0" />
          </radialGradient>
          <radialGradient id={ids.shade} gradientUnits="userSpaceOnUse" cx="0" cy="0" r={SLICE_R}>
            <stop offset="0" stopColor={INK} stopOpacity="0.16" />
            <stop offset={f2((CAP_R + 6) / SLICE_R)} stopColor={INK} stopOpacity="0" />
            <stop offset="0.86" stopColor={INK} stopOpacity="0" />
            <stop offset="1" stopColor={INK} stopOpacity="0.32" />
          </radialGradient>
          <filter id={ids.drop} x="-30%" y="-30%" width="160%" height="160%">
            <feDropShadow dx="1.1" dy="1.6" stdDeviation="0.7" floodColor={INK} floodOpacity="0.5" />
          </filter>
          {layout.mode === 'arc' && layout.slices.map((s) => s.lines.map((_, j) => (
            // turned over, the first line takes the inner band and its baseline the band's outer edge
            <path key={`${s.index}-${j}`} id={ids.arc(s.index, j)} d={s.flip
              ? arcPath(layout.arcRadii[s.lines.length as 1 | 2][s.lines.length - 1 - j] + fs * 0.74, s.mid, Math.min(layout.seg, 170), true)
              : arcPath(layout.arcRadii[s.lines.length as 1 | 2][j], s.mid, Math.min(layout.seg, 170))} />
          )))}
        </defs>

        <circle cx="3" cy="4" r={RIM_R - 0.5} fill={INK} opacity="0.88" />
        <g ref={disc} transform={`rotate(${angle.toFixed(3)})`}>
          {layout.slices.map((s) => <path key={s.index} d={wedge(s.start, s.end)} fill={`url(#${ids.grad(colors.indexOf(colors[s.index]))})`} />)}
          {n > 1 && layout.slices.map((s) => { const [x, y] = xy(SLICE_R, s.start); return <line key={s.index} x1="0" y1="0" x2={f2(x)} y2={f2(y)} className="dw-edge" />; })}
          {layout.slices.map((s) => {
            const o = spin.options[s.index];
            const icon = wheelIcon(o);
            const alone = !s.lines.length;
            const ic = alone ? layout.iconAlone : layout.icon;
            // (turned to stand upright once the wheel has stopped, like the names)
            const img = <image href={icon} x={f2(-ic.size / 2)} y={f2(-ic.r - ic.size / 2)} width={f2(ic.size)} height={f2(ic.size)} className="dw-icon"
              transform={`rotate(${f2(-(s.mid + rest))} 0 ${f2(-ic.r)})`} onError={iconMissing} />;
            return (
              <g key={s.index} className="dw-label">
                {ic.size > 0 && <g transform={`rotate(${f2(s.mid)})`}>{img}</g>}
                {!alone && layout.mode === 'arc' && s.lines.map((line, j) => (
                  <text key={j} fontSize={f2(fs)} textAnchor="middle"><textPath href={`#${ids.arc(s.index, j)}`} startOffset="50%">{line}</textPath></text>
                ))}
                {!alone && layout.mode === 'radial' && (
                  <g transform={`rotate(${f2(s.mid)}) translate(0 ${f2(-(layout.radialStart + layout.radialInner) / 2)}) rotate(${s.flip ? -90 : 90})`}>
                    <text fontSize={f2(fs)} textAnchor="middle" dominantBaseline="central">
                      {s.lines.map((line, j) => <tspan key={j} x="0" y={f2((j - (s.lines.length - 1) / 2) * fs * 1.05)}>{line}</tspan>)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}
          {layout.slices.map((s) => (s.index === spin.index
            ? <path key={s.index} d={wedge(s.start, s.end, SLICE_R - 1.4)} className="dw-win" />
            : <path key={s.index} d={wedge(s.start, s.end)} className="dw-dim" />))}
          {layout.slices.map((s) => {
            const [x, y] = xy(PEG_R, s.start);
            return (
              <g key={s.index} className="dw-peg">
                <circle cx={f2(x)} cy={f2(y)} r={PEG_SIZE} />
                <circle cx={f2(x - PEG_SIZE * 0.32)} cy={f2(y - PEG_SIZE * 0.32)} r={PEG_SIZE * 0.36} className="dw-peg-hi" />
              </g>
            );
          })}
        </g>
        <circle r={SLICE_R} fill={`url(#${ids.light})`} pointerEvents="none" />
        <circle r={SLICE_R} fill={`url(#${ids.shade})`} pointerEvents="none" />
        <image href="art/wheel/rim.webp" x={-RIM_R} y={-RIM_R} width={RIM_R * 2} height={RIM_R * 2} />
        <image href="art/wheel/cap.webp" x={f2(-CAP_R * 1.12)} y={f2(-CAP_R * 1.12)} width={f2(CAP_R * 2.24)} height={f2(CAP_R * 2.24)} filter={`url(#${ids.drop})`} />
        <g ref={pointer} transform={`rotate(0 0 ${f2(PIVOT_Y)})`}>
          <image href="art/wheel/pointer.webp" x={f2(PTR_X)} y={f2(PTR_Y)} width={PTR.size} height={PTR.size} filter={`url(#${ids.drop})`} />
        </g>
      </svg>
      {landed && winner
        ? <div key="landed" className="wheel-result mo-pop" data-testid="wheel-result" role="status">
            <img className="yd-icon" src={wheelIcon(winner)} alt="" draggable={false} onError={iconMissing} />{winner.name}
          </div>
        : <div key="spinning" className="wheel-result" data-testid="wheel-result" aria-hidden>
            {/* filled from the frame loop: the slice under the pointer */}
            <img ref={liveIcon} className="yd-icon" src={wheelIcon(spin.options[sliceAt(angle, n)] ?? winner)} alt="" draggable={false} onError={iconMissing} /><span ref={liveName} />
          </div>}
    </div>
  );
}
