// North Pole Snowboard Cross on a phone: the controller. Eyes on the shared screen; the phone is tilted to steer
// (or a thumb slides on the gauge where tilt cannot be had, or is not wanted), and one big button jumps. The
// gauge shows the lean: the middle is straight, a step either side carves, the red ends are oversteer, which
// skids and loses speed. The phone only says which way it leans and when Jump was pressed; the room rides the race.
// The duel's two riders and a knockout heat's two to four use the same controller; the knockout's other cards
// (on deck, waiting, through, out) are player/SnowcrossEventCard.tsx, which also uses the lean gauge here.
import { useEffect, useRef, useState } from 'react';
import { nameOf } from '../core/names';
import { snowcrossView } from '../core/minigames/snowcross/view';
import { ArenaWatch } from '../ui/ArenaWatch';
import { arenaPress } from '../ui/arenaPhone';
import { kmh, platePlaces, POP_WORDS } from '../ui/snowcross/fx';
import { ordinal } from '../ui/snowcross/phonewords';
import { lookPicked, myLook, steersByTilt, setWantsSlider, useWardrobe } from '../ui/snowcross/Wardrobe';
import { buzz } from '../ui/sound';
import { SIDE_COLORS, teamColor } from '../ui/teamColors';
import { recentreTilt, startTilt, TILT_WHY } from '../ui/tilt';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/snowcross/snowcross.css';

/** A steer level is sent when it changes, and no more often than this (the room saves every press). */
const SEND_GAP_MS = 150;
const LEVELS = [-3, -2, -1, 0, 1, 2, 3];

export interface Lean {
  byTilt: boolean;
  tilt: ReturnType<typeof useWardrobe>['tilt'];
  /** The lean shown and asked for, -3 to 3. */
  shown: number;
  setThumb: (n: number) => void;
}

/** The lean this phone asks for (from the tilt, the thumb or the arrow keys), sent to the room while `live`.
 *  Space presses `onSpace` (Jump). */
export function useLean(live: boolean, onSpace?: () => void): Lean {
  const { send } = usePlayer();
  const { tilt } = useWardrobe();
  const byTilt = steersByTilt();
  const [thumb, setThumb] = useState(0);
  const want = byTilt ? tilt.level : thumb;
  const sent = useRef({ level: 0, at: 0, timer: 0 });
  const wanted = useRef(0);
  useEffect(() => {
    if (!live) return;
    const s = sent.current;
    const go = () => { s.timer = 0; if (s.level === wanted.current) return; s.level = wanted.current; s.at = Date.now(); void arenaPress(send, { kind: 'steer', level: s.level }); };
    wanted.current = want;
    if (s.timer || s.level === want) return;
    const wait = SEND_GAP_MS - (Date.now() - s.at);
    if (wait <= 0) go(); else s.timer = window.setTimeout(go, wait);
  }, [want, live]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { window.clearTimeout(sent.current.timer); }, []);

  // the keys, for a laptop: arrows lean (Shift leans all the way), Space jumps
  const space = useRef(onSpace);
  space.current = onSpace;
  useEffect(() => {
    if (!live) return;
    const held = new Set<string>();
    const set = (shift: boolean) => setThumb((held.has('ArrowRight') ? 1 : 0) * (shift ? 3 : 2) - (held.has('ArrowLeft') ? 1 : 0) * (shift ? 3 : 2));
    const down = (e: KeyboardEvent) => {
      if (e.key === ' ') { e.preventDefault(); if (!e.repeat) space.current?.(); return; }
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault(); held.add(e.key); setWantsSlider(true); set(e.shiftKey);
    };
    const up = (e: KeyboardEvent) => { if (held.delete(e.key)) set(e.shiftKey); };
    window.addEventListener('keydown', down); window.addEventListener('keyup', up);
    return () => { window.removeEventListener('keydown', down); window.removeEventListener('keyup', up); };
  }, [live]);
  return { byTilt, tilt, shown: want, setThumb };
}

/** The lean gauge and the line under it (how this phone steers, and the switch to the other way). */
export function LeanGauge({ lean }: { lean: Lean }) {
  const { byTilt, tilt, shown, setThumb } = lean;
  // the slider: a thumb anywhere on the gauge is that lean; lifted, straight again
  const fromPointer = (e: React.PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return LEVELS[Math.max(0, Math.min(6, Math.floor(((e.clientX - box.left) / box.width) * 7)))];
  };
  return (
    <>
      <div className={`sx-gauge${byTilt ? '' : ' slide'}`} role="slider" aria-label="Lean" aria-valuemin={-3} aria-valuemax={3} aria-valuenow={shown} data-testid="snowcross-gauge" data-steer={shown} data-by={byTilt ? 'tilt' : 'slider'}
        onPointerDown={byTilt ? undefined : (e) => { e.preventDefault(); try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* a pointer the browser no longer knows */ } setThumb(fromPointer(e)); }}
        onPointerMove={byTilt ? undefined : (e) => { if (e.buttons || e.pointerType === 'touch') setThumb(fromPointer(e)); }}
        onPointerUp={byTilt ? undefined : () => setThumb(0)} onPointerCancel={byTilt ? undefined : () => setThumb(0)}>
        {LEVELS.map((l) => <span key={l} className={`sx-cell${Math.abs(l) === 3 ? ' over' : l === 0 ? ' mid' : ''}${l === shown ? ' on' : ''}`} data-level={l}>{Math.abs(l) === 3 ? 'skid' : l === 0 ? '▲' : ''}</span>)}
      </div>
      <p className="sx-how" data-testid="snowcross-how">
        {byTilt ? <>Tilting the phone. <button type="button" className="sx-link" data-testid="snowcross-recentre" onClick={() => recentreTilt()}>Set straight</button> <button type="button" className="sx-link" data-testid="snowcross-use-slider" onClick={() => setWantsSlider(true)}>Use the slider instead</button></>
          : tilt.state === 'none' ? TILT_WHY[tilt.why]
          : <>Slide a thumb on the bar. <button type="button" className="sx-link" data-testid="snowcross-use-tilt" onClick={() => { setWantsSlider(false); void startTilt(true); }}>Use tilt instead</button></>}
      </p>
    </>
  );
}

/** The controller for a rider in the race. `title`: the bar's middle when it is not one rival (a knockout heat of
 *  three or four); `stake`: what this ride is for (the knockout); `color`: the rider's team (else their side's). */
export function SnowcrossCard({ title, stake, color }: { title?: string; stake?: string; color?: string } = {}) {
  const { game, me, send } = usePlayer();
  const v = snowcrossView(game.arenaView!.view);
  const name = (id: string) => nameOf(game, id, 'Someone');
  const at = v.order.indexOf(me);
  const seat = v.mySeat ?? (at >= 0 ? at : null);
  const live = seat != null && v.stage !== 'done';
  const jump = () => { if (v.stage === 'racing') void arenaPress(send, { kind: 'jump' }, { buzzMs: 12 }); };
  const lean = useLean(live, jump);
  const { tilt } = lean;

  // as the gate goes up: what this rider wears, once, if they chose it on this page; and tilt is tried again (it may need this page's tap)
  const told = useRef('');
  const instance = game.arenaView!.instanceId;
  useEffect(() => {
    if (seat == null || v.stage !== 'gate' || told.current === instance) return;
    told.current = instance;
    if (lookPicked()) void arenaPress(send, { kind: 'look', look: myLook() });
    if (tilt.state === 'off') void startTilt(false);
  }, [seat, v.stage, instance]); // eslint-disable-line react-hooks/exhaustive-deps

  // how the last press of Jump went: a word and a buzz
  const pop = seat != null ? v.pops[seat] : null;
  const popSeen = useRef(pop?.n ?? 0);
  const [popAt, setPopAt] = useState(0);
  useEffect(() => {
    if (!pop || pop.n === popSeen.current) return;
    popSeen.current = pop.n; setPopAt(Date.now());
    buzz(pop.grade === 'perfect' ? [30, 30, 60] : pop.grade === 'miss' ? 8 : 25);
    const t = window.setTimeout(() => setPopAt(0), 1100);
    return () => window.clearTimeout(t);
  }, [pop?.n]); // eslint-disable-line react-hooks/exhaustive-deps

  if (seat == null) {
    const [a, b] = v.order;
    return <ArenaWatch testid="snowcross-card" title={`${name(a)} vs ${name(b)}`} line="Watch the shared screen: they are racing down the hill. First over the line takes it." />;
  }
  // (every lane in the race: the duel's two, a heat's two to four)
  const lanes = v.order.map((id, i) => ({ id, i })).filter((x) => !!x.id && !!v.race.r[x.i]);
  const rivals = lanes.filter((x) => x.i !== seat);
  const mine = v.race.r[seat];
  // (the shared screen's rule for the plates: riders level with the rider ahead share that rider's place)
  const place = platePlaces(lanes.map((x) => v.race.r[x.i]), v.stage !== 'gate' && v.stage !== 'board')[Math.max(0, lanes.findIndex((x) => x.i === seat))] || 0;
  const rival = rivals.length === 1 ? rivals[0].id : '';
  const word = v.stage === 'gate' || v.stage === 'board' ? 'In the gate: get ready'
    : v.stage === 'done' ? (v.winner === me ? 'You win the race!' : v.winner ? `${name(v.winner)} wins the race` : 'A dead heat: the host decides')
    : mine.done ? 'Over the line!'
    : popAt && pop ? POP_WORDS[pop.grade]
    : Math.abs(mine.steer) >= 3 ? 'Skidding: ease off' : Math.abs(mine.x) > 9 ? 'Soft snow: back on the course' : '';
  const shown = lean.shown;
  return (
    <div className={`ap sx-card${v.stage === 'racing' ? '' : ' waiting'}${Math.abs(shown) >= 3 ? ' skid' : ''}`} style={{ ['--team' as string]: color || (seat < 2 ? SIDE_COLORS[seat] : teamColor(seat % 2)) }} data-testid="snowcross-card" data-status="riding" data-steer={shown} data-by={lean.byTilt ? 'tilt' : 'slider'}>
      <div className="ap-bar">
        <span className="ap-pill" data-testid="snowcross-place" data-place={place}>{!place ? 'Gate' : `${ordinal(place)}${lanes.length > 2 ? ` of ${lanes.length}` : ''}`}</span>
        <span className="ap-mid" data-testid="snowcross-vs">{rival ? `You vs ${name(rival)}` : title || ''}</span>
        <span className="ap-clock" data-testid="snowcross-speed">{kmh(mine.v)} km/h</span>
      </div>
      {stake && <p className="sx-stake" data-testid="snowcross-stake">{stake}</p>}
      <div className="ap-word sx-word" aria-live="polite" data-testid="snowcross-word">{word || (lean.byTilt ? 'Tilt to steer' : 'Slide to steer')}</div>
      <LeanGauge lean={lean} />
      <button type="button" className={`sx-jump${popAt && pop ? ` ${pop.grade}` : ''}`} disabled={v.stage !== 'racing' || !!mine.done} data-testid="snowcross-jump" aria-label="Jump: press at the lip of a jump"
        onPointerDown={(e) => { e.preventDefault(); jump(); }}>
        <span className="sx-jump-big">Jump</span><span className="sx-jump-small">press at the lip</span>
      </button>
    </div>
  );
}
