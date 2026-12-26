// Some Assembly Required on a phone: a thumb pad to walk and one big button that says what it will do where
// you stand. Everything else is on the shared screen.
import { useEffect, useRef, useState } from 'react';
import { teamIndexOf } from '../core/minigames/engines/teams';
import { floorAt, jobOf, whereTo, WORKSHOP_TEAMS, workshopView } from '../core/minigames/workshop/workshop';
import { useArenaNow } from '../net/hooks';
import { ArenaWatch } from '../ui/ArenaWatch';
import { arenaPress, teamOutcome, useOnChange, UsThem } from '../ui/arenaPhone';
import { secsLeft } from '../ui/clock';
import { buzz } from '../ui/sound';
import { SIDE_COLORS } from '../ui/teamColors';
import { usePlayer } from './PlayerContext';
import { PART_BOX } from '../ui/workshopArt';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/workshop.css';

type Push = { x: number; y: number };
/** How far a thumb moves before it counts, how far the knob follows it (px), and the least time between two pushes sent. */
const DEAD = 12, REACH = 52, EVERY_MS = 90;
const KEYS: Record<string, Push> = { ArrowLeft: { x: -1, y: 0 }, ArrowRight: { x: 1, y: 0 }, ArrowUp: { x: 0, y: -1 }, ArrowDown: { x: 0, y: 1 } };
/** One of sixteen ways (so a trembling thumb is not a message each time). */
const way = (p: Push | null): Push => { if (!p) return { x: 0, y: 0 }; const a = (Math.round((Math.atan2(p.y, p.x) * 8) / Math.PI) * Math.PI) / 8; return { x: Math.round(Math.cos(a) * 100) / 100, y: Math.round(Math.sin(a) * 100) / 100 }; };

function WalkPad({ on, art, push }: { on: boolean; art: string; push: (p: Push) => void }) {
  const pad = useRef<HTMLDivElement>(null), sent = useRef<Push>({ x: 0, y: 0 }), want = useRef<Push>({ x: 0, y: 0 }), last = useRef(0), timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [knob, setKnob] = useState<Push | null>(null);
  const latest = useRef(push); latest.current = push;
  const flush = () => { timer.current = null; const w = want.current; if (w.x === sent.current.x && w.y === sent.current.y) return; sent.current = w; last.current = Date.now(); latest.current(w); };
  const set = (p: Push | null) => { setKnob(p); want.current = way(p); if (!timer.current) { const wait = p ? EVERY_MS - (Date.now() - last.current) : 0; if (wait > 0) timer.current = setTimeout(flush, wait); else flush(); } };
  const act = useRef(set); act.current = set;
  useEffect(() => {
    const down = new Set<string>();
    const said = () => { let x = 0, y = 0; for (const k of down) { x += KEYS[k].x; y += KEYS[k].y; } act.current(x || y ? { x: x * REACH, y: y * REACH } : null); };
    const press = (e: KeyboardEvent) => { if (!KEYS[e.key]) return; e.preventDefault(); if (!e.repeat) { down.add(e.key); said(); } };
    const lift = (e: KeyboardEvent) => { if (down.delete(e.key)) said(); };
    const drop = () => { if (down.size) { down.clear(); said(); } };
    window.addEventListener('keydown', press); window.addEventListener('keyup', lift); window.addEventListener('blur', drop);
    return () => { window.removeEventListener('keydown', press); window.removeEventListener('keyup', lift); window.removeEventListener('blur', drop); if (timer.current) clearTimeout(timer.current); };
  }, []);
  const read = (e: React.PointerEvent) => {
    const b = pad.current!.getBoundingClientRect(), x = e.clientX - (b.left + b.width / 2), y = e.clientY - (b.top + b.height / 2), far = Math.hypot(x, y), k = Math.min(1, REACH / (far || 1));
    set(far < DEAD ? null : { x: x * k, y: y * k });
  };
  const lift = () => set(null);
  return (
    <div ref={pad} className={`ws-pad${knob ? ' held' : ''}`} data-testid="ws-pad" role="application" aria-label="Walk: push the way you want to go on the shared screen, or use the arrow keys" aria-disabled={!on}
      onPointerDown={(e) => { if (!on) return; e.currentTarget.setPointerCapture(e.pointerId); read(e); }}
      onPointerMove={(e) => { if (on && e.currentTarget.hasPointerCapture(e.pointerId)) read(e); }}
      onPointerUp={lift} onPointerCancel={lift}>
      <svg className="ws-ways" viewBox="-50 -50 100 100" aria-hidden="true">{[0, 90, 180, 270].map((a) => <path key={a} d="M-6 -39 L0 -46 L6 -39" transform={`rotate(${a})`} />)}</svg>
      <span className="ws-knob" style={{ transform: `translate(${knob?.x ?? 0}px, ${knob?.y ?? 0}px)` }}><img src={art} alt="" draggable={false} /></span>
    </div>
  );
}

export function WorkshopCard() {
  const { game, me, send } = usePlayer();
  const av = game.arenaView!, v = workshopView(av.view), now = useArenaNow(av, 100), i = teamIndexOf(v.teams, me), t = v.teams[i];
  const job = t ? jobOf(v, { ...t, floor: floorAt(v, t, now) }, me) : { kind: 'idle' as const, label: '' };
  const thing = t?.floor.things.find((x) => x.by.includes(me)), holds = !!thing;
  // what is in hand, on the button: a present, a toy, or the one part
  const slots = thing?.what === 'toy' ? [0, 2, 1, 3] : [thing?.what === 'part' ? [0, 1, 3][thing.piece ?? 2] : 1];
  useOnChange(holds, (has) => { if (has) buzz(30); });
  const running = v.stage !== 'done' && av.pausedAt == null, press = useRef(() => {});
  press.current = () => { if (running) void arenaPress(send, { kind: 'use' }, { buzzMs: 15 }); };
  useEffect(() => { const key = (e: KeyboardEvent) => { if (e.key === ' ' && !e.repeat) { e.preventDefault(); press.current(); } }; window.addEventListener('keydown', key); return () => window.removeEventListener('keydown', key); }, []);
  if (!t) return <ArenaWatch testid="ws-card" title="Some Assembly Required" line="Watch the shared screen and shout advice." />;
  const outcome = v.stage === 'done' ? teamOutcome(v.winner, t.teamId) : null;
  return (
    <div className="ap ws-card" style={{ ['--team' as string]: SIDE_COLORS[i] }} data-testid="ws-card">
      <div className="ap-bar">
        <span className="ap-pill" data-testid="ws-my-team">{WORKSHOP_TEAMS[i]}</span>
        <UsThem label="Toys on the sleigh" testid="ws-phone-score" ours={t.loaded} theirs={v.teams[1 - i].loaded} oursColor={SIDE_COLORS[i]} theirsColor={SIDE_COLORS[1 - i]} />
        {!outcome && <span className="ap-clock">{secsLeft(v.endsAt, now)}s</span>}
      </div>
      <p className={`ap-word ${outcome?.cls ?? ''}`} role="status" data-testid="ws-word">{outcome?.text || whereTo(v, t, me) || 'Eyes on the shared screen'}</p>
      <WalkPad on={running} art={`/art/workshop/me${Math.max(0, t.members.indexOf(me)) % 4}-${i ? 'green' : 'red'}.webp`} push={(p) => void arenaPress(send, { kind: 'push', ...p })} />
      <button type="button" className={`ws-use${job.kind === 'idle' ? ' idle' : ''}`} data-testid="ws-use" data-job={job.kind} disabled={!running} onPointerDown={() => press.current()} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); press.current(); } }}>{thing && (
        <svg viewBox={thing.what === 'gift' ? '0 0 100 100' : thing.what === 'toy' ? '0 0 100 84' : PART_BOX[thing.kind][slots[0]].join(' ')} aria-hidden="true" data-testid="ws-in-hand">
          {thing.what === 'gift' ? <image href={`/art/workshop/gift-${i ? 'green' : 'red'}.webp`} width="100" height="100" /> : slots.map((n) => <image key={n} href={`/art/workshop/toy${thing.kind}-${n}.webp`} width="100" height="84" />)}
        </svg>)}<span>{job.label}</span></button>
    </div>
  );
}
