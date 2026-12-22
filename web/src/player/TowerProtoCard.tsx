import { useMemo, useState } from 'react';
import { ArenaWatch } from '../ui/ArenaWatch';
import { branchOf, DEFENDERS, defenderArt, defenderName, runnerPos } from '../core/minigames/engines/paths';
import { protoView, TEAM_NAMES, unitPoint } from '../core/minigames/towerproto/view';
import type { ProtoView } from '../core/minigames/towerproto/view';
import type { Shooter } from '../core/minigames/engines/paths';
import { useArenaNow } from '../net/hooks';
import { arenaPress, teamOutcome, useOnDrop, useSaid, UsThem } from '../ui/arenaPhone';
import { secsLeft } from '../ui/clock';
import { buzz } from '../ui/sound';
import { SIDE_COLORS } from '../ui/teamColors';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/towerproto.css';

const SHOTS = [['snowball', 'Snowball', 'One toy'], ['cannon', 'Cannon', 'Hits a crowd'], ['frost', 'Frost', 'Slows toys']] as const;

function RoadPad({ v, me, move }: { v: ProtoView; me: Shooter; move: (to: number, lane: number) => void }) {
  const map = v.rules.map;
  const paths = useMemo(() => [0, 1].map((lane) => Array.from({ length: 201 }, (_, i) => {
    const to = i / 200;
    return { ...unitPoint({ map }, me.side, to, lane), to, lane };
  })), [map, me.side]);
  const here = unitPoint({ map }, me.side, runnerPos(me, v.rules), me.lane);
  const target = me.goal == null ? null : unitPoint({ map }, me.side, me.goal, me.goalLane);
  return <svg className="tp-road" viewBox="0 0 192 108" role="slider" aria-label="Run along the road" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(runnerPos(me, v.rules) * 100)}
    aria-description="Tap the road. Arrow keys move along it. Up and down choose a branch." tabIndex={0} data-testid="tp-road"
    onKeyDown={(e) => {
      if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      move(Math.max(0, Math.min(1, (me.goal ?? runnerPos(me, v.rules)) + (e.key === 'ArrowLeft' ? -0.05 : e.key === 'ArrowRight' ? 0.05 : 0))), e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? 0 : me.goalLane ?? me.lane ?? 0);
    }}
    onPointerDown={(e) => {
      const svg = e.currentTarget, matrix = svg.getScreenCTM();
      if (!matrix) return;
      const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse());
      let best = paths[0][0], distance = Infinity;
      for (const path of paths) for (const point of path) {
        const d = (pt.x-point.x)**2 + (pt.y-point.y)**2;
        if (d < distance) { best = point; distance = d; }
      }
      move(best.to, best.lane);
    }}>
    {paths.map((path, i) => <polyline key={i} points={path.map((q) => q.x + ',' + q.y).join(' ')} fill="none" stroke="#a4c5c9" strokeWidth="4" strokeLinejoin="round" />)}
    {[0, 1].map((end) => { const q = paths[0][end * 200]; return <g key={end} transform={'translate(' + q.x + ' ' + q.y + ')'}><circle r="4" fill={SIDE_COLORS[end ? me.side : 1-me.side]} /><text textAnchor="middle" y={q.y < 50 ? -7 : 10}>{end ? 'Your tree' : 'Their tree'}</text></g>; })}
    {v.field.units.filter((u) => u.foe === me.side && u.pos >= 0).map((u) => {
      const q = unitPoint(v.rules, u.foe, u.pos, Math.max(0, branchOf(v.field, u, v.rules)) % 2);
      return <circle key={u.id} cx={q.x} cy={q.y} r="1.8" fill="#b64a35" />;
    })}
    {target && <circle cx={target.x} cy={target.y} r="4" fill="none" stroke="#b86d19" strokeWidth="1.5" />}
    <circle cx={here.x} cy={here.y} r="5" fill={SIDE_COLORS[me.side]} stroke="white" strokeWidth="1" />
    <image href={defenderArt(me.character!)} x={here.x-7} y={here.y-12} width="14" height="14" />
  </svg>;
}

export function TowerProtoCard() {
  const { game, me, send } = usePlayer();
  const av = game.arenaView!, v = protoView(av.view), now = useArenaNow(av, 200);
  const [choosing, setChoosing] = useState(false), [said, setSaid] = useSaid();
  const elf = v.field.shooters.find((s) => s.id === me);
  const mine = Math.max(0, v.field.sides[elf?.side ?? 0].lives);
  useOnDrop(mine, () => buzz([60, 40, 60]));
  if (!elf) return <ArenaWatch testid="tp-card" title="Elf Tower Wars" line="Watch the shared screen and cheer on the defenders." />;
  const ti = elf.side, running = v.stage !== 'done', kind = elf.character!, color = SIDE_COLORS[ti];
  const picker = running && (choosing || !elf.chosen);
  const outcome = running ? null : teamOutcome(v.winner, ti === 0 ? 'A' : 'B');
  const press = (action: Record<string, unknown>) => arenaPress(send, action, { buzzMs: 15, onRefused: () => setSaid('Choose an available option') });
  return <div className="ap tp-pad-card tp-runner-pad" style={{ ['--team' as string]: color }} data-testid="tp-card">
    <div className="ap-bar"><span className="ap-pill" data-testid="tp-my-team">{TEAM_NAMES[ti]}</span>
      <UsThem label="Presents left" testid="tp-score" ours={mine} theirs={Math.max(0, v.field.sides[1-ti].lives)} oursColor={color} theirsColor={SIDE_COLORS[1-ti]} />
      {running && (v.stage === 'sudden' || secsLeft(v.endsAt, now) <= 20) && <span data-testid="tp-phone-clock">{v.stage === 'sudden' ? 'Sudden death' : secsLeft(v.endsAt,now) + 's'}</span>}
    </div>
    <button type="button" className="tp-identity" disabled={!running || !elf.chosen} aria-expanded={picker} onClick={() => setChoosing(!choosing)}>
      <img src={defenderArt(kind)} alt="" /><strong>{defenderName(kind)}</strong><span>{!elf.chosen ? 'Pick your defender' : choosing ? 'Done' : 'Choose character'}</span>
    </button>
    {picker ? <div className="tp-choices" aria-label="Choose your character">{DEFENDERS.map((k) => {
      const taken = v.field.shooters.some((s) => s.side === ti && s.id !== me && s.chosen && s.character === k);
      return <button type="button" key={k} disabled={taken} aria-pressed={kind === k} onClick={() => { void press({kind:'character', to:k}).then((ok) => { if (ok) setChoosing(false); }); }}>
        <img src={defenderArt(k)} alt="" /><b>{defenderName(k)}</b><small>{taken ? 'On your team' : kind === k ? (elf.chosen ? 'You' : 'Suggested') : ''}</small></button>;
    })}{said && <span role="status">{said}</span>}</div> : <>
      <strong className="tp-instruction" data-testid="tp-word">{outcome?.text || said || 'Tap the road to run'}</strong>
      <RoadPad v={v} me={elf} move={(to, lane) => { if (running) void press({kind:'move', to, lane}); }} />
      <div className="tp-loadout"><b>Automatic throw</b><div>{SHOTS.map(([id, label, note]) => <button type="button" key={id} className="tp-btn weapon" data-testid={'tp-weapon-' + id} disabled={!running || id === elf.weapon} aria-pressed={id === elf.weapon} onClick={() => void press({kind:'switch', to:id})}><b>{label}</b><small>{note}</small></button>)}</div></div>
    </>}
  </div>;
}
