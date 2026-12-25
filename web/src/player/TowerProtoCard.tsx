// Elf Snowball Chaos on a phone: only a controller. A thumb pad to run (push the way to go on the shared screen), the two
// things a full charge buys, and three launchers. No map and no toys here: eyes on the shared screen.
import { useEffect, useRef, useState } from 'react';
import { charged, chargeOf, defenderArt, defenderName, walkRunner } from '../core/minigames/engines/paths';
import { protoView, steerTo, TEAM_NAMES } from '../core/minigames/towerproto/view';
import type { ProtoView } from '../core/minigames/towerproto/view';
import { useArenaNow } from '../net/hooks';
import { ArenaWatch } from '../ui/ArenaWatch';
import { arenaPress, teamOutcome, useOnChange, useOnDrop, useSaid, UsThem } from '../ui/arenaPhone';
import { secsLeft } from '../ui/clock';
import { buzz } from '../ui/sound';
import { SIDE_COLORS } from '../ui/teamColors';
import { useKeptDefender } from './DefenderPick';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/towerproto.css';

const LAUNCHERS = [['snowball', 'Snowball', 'Hits one toy hard'], ['cannon', 'Cannon', 'Hits a group, softer'], ['frost', 'Frost', 'Slows toys, no damage']] as const;
type Push = { x: number; y: number };
/** How far a thumb moves before it counts, how far the knob follows it (px), and how often a held push is looked at again. */
const DEAD = 12, REACH = 52, AGAIN_MS = 120;
const KEYS: Record<string, Push> = { ArrowLeft: { x: -1, y: 0 }, ArrowRight: { x: 1, y: 0 }, ArrowUp: { x: 0, y: -1 }, ArrowDown: { x: 0, y: 1 } };

/** Run the way the thumb pushes for as long as it is held; let go to stand still. */
function ThumbPad({ v, me, now, on, move }: { v: ProtoView; me: string; now: number; on: boolean; move: (to: number, lane: number) => void }) {
  const pad = useRef<HTMLDivElement>(null);
  const push = useRef<Push | null>(null);
  const [knob, setKnob] = useState<Push | null>(null);
  const latest = useRef({ v, now, on, move });
  latest.current = { v, now, on, move };
  const asked = useRef<{ to: number; lane: number } | null>(null);
  /** Where this runner is by now (the room last said where it was a moment ago). */
  const here = () => {
    const { v, now } = latest.current, s = { ...v.field.shooters.find((x) => x.id === me)! };
    walkRunner(s, v.rules, Math.max(0, now - v.field.asOf));
    return s;
  };
  const go = () => {
    const { v, on, move } = latest.current, p = push.current;
    if (!on || !p) return;
    const s = here(), to = steerTo(v.rules, s.side, s, p.x, p.y);
    if (!to || (asked.current && asked.current.lane === to.lane && Math.abs(asked.current.to - to.to) < 0.012)) return;
    asked.current = to;
    move(to.to, to.lane);
  };
  const set = (p: Push | null) => {
    const was = push.current;
    push.current = p; setKnob(p);
    if (p) { go(); return; }
    asked.current = null;
    if (!was || !latest.current.on) return;
    const s = here();
    if (s.goal != null) latest.current.move(s.pos, s.lane ?? 0);
  };
  const act = useRef({ go, set });
  act.current = { go, set };
  const held = !!knob;
  // a held push is looked at again as the runner gets along: round the next bend, into the next fork
  useEffect(() => { if (!held) return; const id = setInterval(() => act.current.go(), AGAIN_MS); return () => clearInterval(id); }, [held]);
  // the arrow keys do the same on a laptop
  useEffect(() => {
    const down = new Set<string>();
    const said = () => { let x = 0, y = 0; for (const k of down) { x += KEYS[k].x; y += KEYS[k].y; } act.current.set(x || y ? { x: x * REACH, y: y * REACH } : null); };
    const press = (e: KeyboardEvent) => { if (!KEYS[e.key]) return; e.preventDefault(); if (!e.repeat) { down.add(e.key); said(); } };
    const lift = (e: KeyboardEvent) => { if (down.delete(e.key)) said(); };
    const drop = () => { if (down.size) { down.clear(); said(); } };
    window.addEventListener('keydown', press); window.addEventListener('keyup', lift); window.addEventListener('blur', drop);
    return () => { window.removeEventListener('keydown', press); window.removeEventListener('keyup', lift); window.removeEventListener('blur', drop); };
  }, []);
  const read = (e: React.PointerEvent) => {
    const b = pad.current!.getBoundingClientRect(), x = e.clientX - (b.left + b.width / 2), y = e.clientY - (b.top + b.height / 2), far = Math.hypot(x, y);
    if (far < DEAD) return set(null);
    const k = Math.min(1, REACH / far);
    set({ x: x * k, y: y * k });
  };
  const lift = () => set(null);
  return (
    <div ref={pad} className={`tp-thumb${held ? ' held' : ''}`} data-testid="tp-pad" role="application" aria-label="Run: push the way you want to go on the shared screen, or use the arrow keys" aria-disabled={!on}
      onPointerDown={(e) => { if (!on) return; e.currentTarget.setPointerCapture(e.pointerId); read(e); }}
      onPointerMove={(e) => { if (on && e.currentTarget.hasPointerCapture(e.pointerId)) read(e); }}
      onPointerUp={lift} onPointerCancel={lift} onLostPointerCapture={lift}>
      <i className="up" /><i className="right" /><i className="down" /><i className="left" />
      <span className="tp-knob" style={{ transform: `translate(${knob?.x ?? 0}px, ${knob?.y ?? 0}px)` }}><img src={defenderArt(v.field.shooters.find((s) => s.id === me)!.character, v.field.shooters.find((s) => s.id === me)!.side)} alt="" draggable={false} /></span>
    </div>
  );
}

export function TowerProtoCard() {
  const { game, me, send } = usePlayer();
  const av = game.arenaView!, v = protoView(av.view), now = useArenaNow(av, 100);
  const [said, setSaid] = useSaid();
  const elf = v.field.shooters.find((s) => s.id === me);
  const mine = Math.max(0, v.field.sides[elf?.side ?? 0].lives);
  useOnDrop(mine, () => buzz([60, 40, 60]));
  const full = !!elf && charged(elf, v.rules);
  useOnChange(full, (is) => { if (is) buzz([25, 40, 25]); });
  useKeptDefender(elf, av.instanceId);
  if (!elf) return <ArenaWatch testid="tp-card" title="Elf Snowball Chaos" line="Watch the shared screen and cheer on the defenders." />;
  const ti = elf.side, running = v.stage !== 'done', color = SIDE_COLORS[ti], level = chargeOf(elf, v.rules);
  const outcome = running ? null : teamOutcome(v.winner, ti === 0 ? 'A' : 'B');
  const press = (action: Record<string, unknown>, no?: string) => void arenaPress(send, action, { buzzMs: 15, ...(no ? { onRefused: () => setSaid(no) } : {}) });
  const spend = (kind: 'big' | 'send', name: string, note: string, no: string) => (
    <button type="button" className={`tp-spend ${kind}`} data-testid={`tp-${kind}`} disabled={!running || !full} onPointerDown={() => press({ kind }, no)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); press({ kind }, no); } }}>
      <i style={{ height: `${level * 100}%` }} aria-hidden /><b>{name}</b><small>{note}</small>
    </button>
  );
  return (
    <div className="ap tp-card" style={{ ['--team' as string]: color }} data-testid="tp-card" data-charged={full}>
      <div className="ap-bar">
        <span className="ap-pill" data-testid="tp-my-team">{TEAM_NAMES[ti]}</span>
        <UsThem label="Presents left" testid="tp-score" ours={mine} theirs={Math.max(0, v.field.sides[1 - ti].lives)} oursColor={color} theirsColor={SIDE_COLORS[1 - ti]} />
        {running && (v.stage === 'sudden' || secsLeft(v.endsAt, now) <= 20) && <span className="ap-clock" data-testid="tp-phone-clock">{v.stage === 'sudden' ? 'Sudden death' : `${secsLeft(v.endsAt, now)}s`}</span>}
      </div>
      <p className={`ap-word ${outcome?.cls ?? ''}`} role="status" data-testid="tp-word">{outcome?.text || said || <span>You are the <b>{defenderName(elf.character).toLowerCase()}</b>. Eyes on the shared screen</span>}</p>
      <div className="tp-launchers" role="radiogroup" aria-label="Launcher">
        {LAUNCHERS.map(([id, label, note]) => (
          <button type="button" key={id} role="radio" aria-checked={id === elf.weapon} className="tp-launcher" data-testid={`tp-weapon-${id}`} disabled={!running} onPointerDown={() => { if (id !== elf.weapon) press({ kind: 'switch', to: id }); }} onKeyDown={(e) => { if ((e.key === 'Enter' || e.key === ' ') && id !== elf.weapon) { e.preventDefault(); press({ kind: 'switch', to: id }); } }}>
            <b>{label}</b><small>{note}</small>
          </button>
        ))}
      </div>
      <div className="tp-hands">
        <ThumbPad v={v} me={me} now={now} on={running && av.pausedAt == null} move={(to, lane) => press({ kind: 'move', to, lane })} />
        <div className="tp-spends">
          {spend('big', 'Big One', 'Hits and stuns every toy near you', 'No toys near you: run to them first')}
          {spend('send', 'Send a bear', `Steals ${v.rules.units[v.rules.send.kind]?.leak ?? 1} of their presents`, 'Not now')}
        </div>
      </div>
    </div>
  );
}
