// Before a North Pole Snowboard Cross race, on the rider's phone: who they ride as, what they wear, and how they
// steer. The choice is kept by the page for as long as it is open (nothing is saved on the device). The room is told
// as it is chosen, and again by the game's card if the room's copy differs (player/SnowcrossEventCard.tsx) or as the
// duel's gate goes up (player/SnowcrossCard.tsx). Tapping here is also what lets an iPhone switch tilt on.
import { useEffect, useRef, useState } from 'react';
import { BOARDS, DEFAULT_LOOK, GOGGLES, HATS, JACKETS, RIDER_KINDS, SCARVES } from '../../core/minigames/snowcross/view';
import type { RiderLook } from '../../core/minigames/snowcross/view';
import { onTiltChange, startTilt, TILT_WHY, tiltNow } from '../tilt';
import { BOARD_NAMES, GOGGLE_NAMES, HAT_NAMES, JACKET_HEX, JACKET_NAMES, KIND_HEX, KIND_NAMES, SCARF_NAMES } from './fx';
import './snowcross.css';
import type { RiderPreview } from './preview3d';

let chosen: RiderLook = { ...DEFAULT_LOOK };
/** The rider has chosen something on this page (a page opened afresh knows nothing, and must not undo a look the room has). */
let picked = false;
/** Steer with the slider. It is how every phone starts: it works on any phone, with nothing to switch on. A rider
 *  who would sooner tilt picks that on the Steering tab (or on the card, mid-race). */
let slider = true;
const heard = new Set<() => void>();
export const myLook = (): RiderLook => chosen;
export const lookPicked = () => picked;
/** One string for a look, to compare two. */
export const lookKey = (l: RiderLook) => `${l.kind}|${l.jacket}|${l.board}|${l.hat}|${l.scarf}|${l.goggles}`;
export const wantsSlider = () => slider;
export function setWantsSlider(on: boolean) { slider = on; heard.forEach((f) => f()); }
function setLook(next: Partial<RiderLook>) { chosen = { ...chosen, ...next }; picked = true; heard.forEach((f) => f()); }
/** Re-render when the wardrobe or the tilt reader changes. */
export function useWardrobe() {
  const [, bump] = useState(0);
  useEffect(() => { const f = () => bump((n) => n + 1); heard.add(f); const off = onTiltChange(f); return () => { heard.delete(f); off(); }; }, []);
  return { look: chosen, slider, tilt: tiltNow() };
}
/** How this phone steers now: tilt when it is on and wanted, else the slider. */
export const steersByTilt = () => !slider && tiltNow().state === 'on';

type TabId = 'kind' | 'hat' | 'scarf' | 'goggles' | 'board' | 'jacket' | 'steer';

export function Wardrobe({ team, onLook }: { team: string; onLook?: (look: RiderLook) => void }) {
  const { look, slider: bySlider, tilt } = useWardrobe();
  // the slider is the default; the tilt reader is still woken as the wardrobe opens, so choosing tilt is one tap
  // (a phone that needs a tap first says so on the button)
  useEffect(() => { if (tiltNow().state === 'off') void startTilt(false); }, []);
  const tap = () => { if (tiltNow().state !== 'on') void startTilt(true); };
  // the rider as chosen, in 3D, turning: three.js is fetched for this when the wardrobe opens, and only then
  const canvas = useRef<HTMLCanvasElement>(null);
  const preview = useRef<RiderPreview | null>(null);
  const [noPreview, setNoPreview] = useState(false);
  const shown = useRef({ look, team });
  shown.current = { look, team };
  useEffect(() => {
    let gone = false;
    import('./preview3d').then(({ createRiderPreview }) => {
      if (gone || !canvas.current) return;
      preview.current = createRiderPreview(canvas.current);
      preview.current.set(shown.current.look, shown.current.team);
    }).catch(() => setNoPreview(true));
    return () => { gone = true; preview.current?.dispose(); preview.current = null; };
  }, []);
  const key = lookKey(look);
  useEffect(() => { preview.current?.set(look, team); }, [key, team]); // eslint-disable-line react-hooks/exhaustive-deps
  // the room is told as the choice is made, so the shared screen shows the rider being dressed; a choice still
  // waiting when the wardrobe goes (the briefing ends) is sent as it goes, not dropped
  const tell = useRef(onLook);
  tell.current = onLook;
  const due = useRef<RiderLook | null>(null);
  useEffect(() => {
    if (!picked) return;
    due.current = look;
    const t = setTimeout(() => { due.current = null; tell.current?.(look); }, 180);
    return () => clearTimeout(t);
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { if (due.current) tell.current?.(due.current); }, []);
  // one slot is open at a time (a tab each), so the wardrobe stays one screen however much there is to wear
  const [tab, setTab] = useState<TabId>('kind');
  const row = <T extends string>(label: string, list: readonly T[], value: string, names: Record<string, string>, set: (v: T) => void, swatch: ((v: T) => string) | null, id: string) => (
    <div className="sx-w-opts" role="radiogroup" aria-label={label} data-testid={`snowcross-row-${id}`}>
      {list.map((v) => (
        <button key={v} type="button" role="radio" aria-checked={value === v} className={`sx-w-opt${value === v ? ' on' : ''}`} data-testid={`snowcross-${id}-${v}`}
          onClick={() => { tap(); set(v); }}>
          {swatch && <i style={{ background: swatch(v) }} aria-hidden />}{names[v]}
        </button>
      ))}
    </div>
  );
  const byTilt = tilt.state === 'on' && !bySlider;
  const tabs: { id: TabId; label: string; body: () => JSX.Element }[] = [
    { id: 'kind', label: 'Rider', body: () => row('Ride as', RIDER_KINDS, look.kind, KIND_NAMES, (kind) => setLook({ kind }), (v) => KIND_HEX[v]?.body || team, 'kind') },
    { id: 'hat', label: 'Hat', body: () => row('Hat', HATS, look.hat, HAT_NAMES, (hat) => setLook({ hat }), null, 'hat') },
    { id: 'scarf', label: 'Scarf', body: () => row('Scarf', SCARVES, look.scarf, SCARF_NAMES, (scarf) => setLook({ scarf }), null, 'scarf') },
    { id: 'goggles', label: 'Goggles', body: () => row('Goggles', GOGGLES, look.goggles, GOGGLE_NAMES, (goggles) => setLook({ goggles }), null, 'goggles') },
    { id: 'board', label: 'Board', body: () => row('Board', BOARDS, look.board, BOARD_NAMES, (board) => setLook({ board }), null, 'board') },
    { id: 'jacket', label: 'Colour', body: () => row('Jacket or scarf colour', JACKETS, look.jacket, JACKET_NAMES, (jacket) => setLook({ jacket }), (v) => JACKET_HEX[v] || team, 'jacket') },
    { id: 'steer', label: 'Steering', body: () => (
      <div className="sx-w-opts" role="radiogroup" aria-label="Steer by" data-testid="snowcross-row-steer">
        <button type="button" role="radio" aria-checked={!byTilt} className={`sx-w-opt${!byTilt ? ' on' : ''}`} data-testid="snowcross-steer-slider" onClick={() => setWantsSlider(true)}>A slider</button>
        <button type="button" role="radio" aria-checked={byTilt} className={`sx-w-opt${byTilt ? ' on' : ''}`} data-testid="snowcross-steer-tilt" disabled={tilt.state === 'none'}
          onClick={() => { setWantsSlider(false); void startTilt(true); }}>{tilt.state === 'tap' ? 'Tilt (tap to switch on)' : tilt.state === 'asking' ? 'Tilt…' : 'Tilting the phone'}</button>
        {tilt.state === 'none' && <p className="sx-w-why" role="status" data-testid="snowcross-tilt-why">{TILT_WHY[tilt.why]}</p>}
      </div>
    ) },
  ];
  return (
    <div className="sx-wardrobe" data-testid="snowcross-wardrobe" style={{ ['--team' as string]: team }}>
      {!noPreview && <canvas ref={canvas} className="sx-w-preview" data-testid="snowcross-preview" aria-label={`Your rider: ${KIND_NAMES[look.kind]}`} />}
      <div className="sx-w-tabs" role="tablist" aria-label="What to choose">
        {tabs.map((t) => <button key={t.id} type="button" role="tab" aria-selected={tab === t.id} className={`sx-w-tab${tab === t.id ? ' on' : ''}`} data-testid={`snowcross-tab-${t.id}`} onClick={() => { tap(); setTab(t.id); }}>{t.label}</button>)}
      </div>
      <div className="sx-w-panel" role="tabpanel">{tabs.find((t) => t.id === tab)!.body()}</div>
    </div>
  );
}
