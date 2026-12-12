// Nutcracker Knockout on the TV (and the host console): the ring in 3D (ui/robots/scene3d, loaded
// when the game starts), and over it who is fighting, the parts each robot has left, the rounds won,
// the clock and the big words (Round 2, Fight!, Knockout!). Sounds on the TV only.
import { useRef } from 'react';
import { nameOf } from '../core/names';
import { PARTS } from '../core/minigames/robots/robots';
import { healthPct, robotView } from '../core/minigames/robots/view';
import type { RobotView } from '../core/minigames/robots/view';
import { useServerNow, useServerOffset } from '../net/hooks';
import { ArenaClock, ArenaHud, TeamPanel } from '../ui/ArenaHud';
import { Avatar } from '../ui/avatar';
import { secsLeft } from '../ui/clock';
import { ROBOT_COLORS, PART_NAMES } from '../ui/robots/look';
import { hear } from '../ui/sfx';
import { useNewEvents, useStageSound } from '../ui/useHeard';
import { useScene3d } from '../ui/useScene3d';
import '../ui/arena.css';
import '../ui/robots.css';
import { useHost } from './HostContext';

/** The big word across the ring right now, if any. */
export function splashFor(v: RobotView, now: number, _name?: (id: string) => string): string {
  if (v.stage === 'intro') return v.stageEndsAt - now < 900 ? 'Fight!' : `Round ${v.round}`;
  if (v.stage === 'ko' && v.last) return v.last.how === 'knockout' ? 'Knockout!' : 'Time!';
  if (v.stage === 'done') {
    const [a, b] = v.order;
    const wa = v.wins[a] || 0, wb = v.wins[b] || 0;
    return wa === wb ? 'Level!' : '';                         // (the winner is the results ceremony's to announce: not twice)
  }
  return v.sudden && v.stageEndsAt - now > 18_500 ? 'Sudden death!' : '';
}

export function RobotStage() {
  const { game, tv } = useHost();
  const offset = useServerOffset();
  const ticking = useServerNow(200);
  const av = game.arenaView!;
  const now = av.pausedAt ?? ticking;                    // paused: the fight stands as it was
  const v = robotView(av.view);
  const name = (id: string) => nameOf(game, id, 'Someone');
  const live = useRef({ v, offset, pausedAt: av.pausedAt });
  live.current = { v, offset, pausedAt: av.pausedAt };                 // the frame loop outlives renders: it reads this render's view
  // no WebGL on this screen: the bars and words still tell the fight
  const { canvasRef: canvas, failed } = useScene3d(
    (cv) => import('../ui/robots/scene3d').then(({ createRobotScene }) => createRobotScene(cv)),
    live,
    (scene, now, l) => scene.frame(l.v, now, ROBOT_COLORS),
  );

  // out loud on the TV: each new blow once, the bell, the knockout
  useNewEvents([v.events], {
    on: tv,
    onEach: (e) => {
      const heavy = e.punch === 'heavy';
      if (e.kind === 'hit') { hear(heavy ? 'knockout.heavyHit' : 'knockout.hit'); }
      else if (e.kind === 'counter') hear('knockout.counter');
      else if (e.kind === 'blocked') hear('knockout.blocked');
      else if (e.kind === 'smash') hear('knockout.smash');
      else if (e.kind === 'dodged') hear('knockout.dodged');
      else if (e.kind === 'guard_break') hear('knockout.guardBreak');
    },
  });
  useStageSound(v.stage, tv, (_was, stage) => {
    if (stage === 'fighting') hear('knockout.fight');
    else if (stage === 'ko') hear(v.last?.how === 'knockout' ? 'knockout.ko' : 'knockout.decision');
    else if (stage === 'done') hear('game.win');
  });

  const splash = splashFor(v, now, name);
  const secs = secsLeft(v.stageEndsAt, now);
  const corner = (i: 0 | 1) => {
    const pid = v.order[i], p = game.players?.[pid], f = v.fighters[i];
    const wins = v.wins[pid] || 0;
    const left = v.parts - f.lost.length;
    return (
      <TeamPanel px className="nk-corner" side={i === v.left ? 'left' : 'right'} color={ROBOT_COLORS[i]} style={{ ['--robot' as string]: ROBOT_COLORS[i] }} testId={`robot-corner-${pid}`}>
        <div className="nk-who">
          {p && <Avatar name={p.name} avatar={p.avatar} size={44} />}
          <span className="nk-name">{name(pid)}</span>
          <span className="nk-rounds" aria-label={`${wins} of ${v.roundsToWin} rounds`}>
            {Array.from({ length: v.roundsToWin }, (_, k) => <i key={k} className={k < wins ? 'won' : ''} />)}
          </span>
        </div>
        {/* its health as a bar too (Kevin, 2026-11-23): the parts say what has come off, the bar how close the next one is */}
        <div className="nk-health" role="img" aria-label={`Health ${Math.round(healthPct(f.health, v.maxHealth))}%`} data-testid={`robot-health-${pid}`}><i className={healthPct(f.health, v.maxHealth) <= 34 ? 'low' : ''} style={{ width: `${healthPct(f.health, v.maxHealth)}%` }} /></div>
        <div className="nk-parts" role="img" aria-label={`${left} of ${v.parts} parts left${f.loose ? `, the ${PART_NAMES[f.loose]} is loose` : ''}`} data-testid={`robot-parts-${pid}`}>
          {PARTS.map((part) => (
            <span key={part} className={`nk-part${f.lost.includes(part) ? ' lost' : f.loose === part ? ' loose' : ''}${part === 'head' ? ' head' : ''}`} title={PART_NAMES[part]} />
          ))}
        </div>
      </TeamPanel>
    );
  };
  return (
    <div className="nk-stage" data-testid="robot-stage">
      <canvas ref={canvas} className="nk-canvas" aria-label="Two wind-up robots boxing" />
      {failed && <p className="nk-nogl" role="status">This screen can't draw the ring in 3D: the fight is in the bars above.</p>}
      <ArenaHud px className="nk-hud">
        {corner(v.left)}
        <ArenaClock px className="nk-clock" testId="robot-clock" label={v.stage === 'done' ? 'Final bell' : v.sudden ? 'Sudden death' : `Round ${v.round}`} secs={v.stage === 'fighting' ? secs : null} />
        {corner(v.left === 0 ? 1 : 0)}
      </ArenaHud>
      {splash && <div key={splash} className="nk-splash" role="status" data-testid="robot-splash">{splash}</div>}
    </div>
  );
}
