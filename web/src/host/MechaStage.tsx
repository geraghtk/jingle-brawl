// Mecha Santa Mayhem on the TV (and the host console): the two rooftop tracks in 3D (ui/mecha/scene3d,
// loaded when the game starts), and over them each team's crew (who has which job, whose go it is), how
// far each robot leans, the course with both robots on it, the clock, and the big words (Timber!,
// Jump!, Team A wins!). Sounds on the TV only.
import { useRef } from 'react';
import { nameOf } from '../core/names';
import { leanAt, posAt } from '../core/minigames/engines/walker';
import { JOBS, mechaView, dueJobs } from '../core/minigames/mecha/view';
import type { MechaTeamView } from '../core/minigames/mecha/view';
import { useServerNow, useServerOffset } from '../net/hooks';
import { Avatar } from '../ui/avatar';
import { secsLeft } from '../ui/clock';
import { ArenaClock, ArenaHud, TeamPanel } from '../ui/ArenaHud';
import { EVENT_WORDS, JOB_SHORT, MECHA_COLORS, OBSTACLE_NAMES, OBSTACLE_RECIPE, JOB_COLORS, JOB_INK } from '../ui/mecha/look';
import { hear } from '../ui/sfx';
import { useNewEvents, useStageSound } from '../ui/useHeard';
import { useScene3d } from '../ui/useScene3d';
import '../ui/arena.css';
import '../ui/motion.css';
import '../ui/mecha.css';
import { useHost } from './HostContext';

const WORD_MS = 1300;

export function MechaStage() {
  const { game, tv } = useHost();
  const offset = useServerOffset();
  const ticking = useServerNow(100);
  const av = game.arenaView!;
  const now = av.pausedAt ?? ticking;                    // paused: the race stands as it was
  const v = mechaView(av.view);
  const stage = useRef<HTMLDivElement>(null);
  const live = useRef({ v, offset, pausedAt: av.pausedAt });
  live.current = { v, offset, pausedAt: av.pausedAt };                 // the frame loop outlives renders: it reads this render's view
  // no WebGL on this screen: the bars and words still tell the race
  const { canvasRef: canvas, failed } = useScene3d(
    (cv) => import('../ui/mecha/scene3d').then(({ createMechaScene }) => createMechaScene(cv)),
    live,
    (scene, now, l) => {
      scene.resize();
      // (the scene says when it has split the picture in two: the strips get their labels, with no re-render per frame)
      const { split } = scene.frame(l.v, now, MECHA_COLORS);
      stage.current?.classList.toggle('split', split);
    },
  );

  // out loud on the TV: each new thing a robot does, once; the end (the start is ArenaStage's)
  useNewEvents(v.teams.map((t) => t.walker.events), {
    on: tv,
    onEach: (e, i) => {
      const pitch = i === 0 ? 1 : 0.84;                                 // two robots, two voices
      if (e.kind === 'step' || e.kind === 'stride') hear('mecha.step', pitch);
      else if (e.kind === 'stumble' || e.kind === 'misjump') hear('mecha.stumble', pitch);
      else if (e.kind === 'topple' || e.kind === 'fell') hear('mecha.topple', pitch);
      else if (e.kind === 'hit') hear('mecha.hit', pitch);
      else if (e.kind === 'whiff') hear('mecha.whiff', pitch);
      else if (e.kind === 'smashed') hear('mecha.smashed', pitch);
      else if (e.kind === 'jump') hear('mecha.jump', pitch);
      else if (e.kind === 'boost') hear('mecha.boost', pitch);
      else if (e.kind === 'saved' || e.kind === 'topped') hear('mecha.saved', pitch);
      else if (e.kind === 'grabbed' || e.kind === 'rung') hear('mecha.grab', pitch);
      else if (e.kind === 'slip' || e.kind === 'dropped') hear('mecha.slip', pitch);
      else if (e.kind === 'pump') hear('mecha.pump', pitch);
    },
  });
  useStageSound(v.stage as string, tv, (_was, stage) => { if (stage === 'done') hear('game.win'); else if (stage === 'overtime') hear('game.overtime'); });

  const name = (id: string) => nameOf(game, id, 'Someone');
  const secs = secsLeft(v.endsAt, now);
  const winner = v.stage === 'done' ? v.teams.find((t) => t.teamId === v.winner) : null;
  const pct = (x: number) => `${Math.max(0, Math.min(100, (x / v.course.length) * 100))}%`;

  const panel = (t: MechaTeamView, i: number) => {
    const w = t.walker, lean = leanAt(w, now, t.walk);
    const e = w.events.at(-1);
    const word = e && now - e.at < WORD_MS ? EVENT_WORDS[e.kind] : '';
    const down = w.busy === 'topple' && now < w.busyUntil;
    const due = dueJobs(t, now, v.stage === 'done', v.course);   // whose move it is: their chip lights, and their part of the robot glows (the scene)
    return (
      <TeamPanel className="ms-team" side={i === 0 ? 'left' : 'right'} color={MECHA_COLORS[i]} won={winner === t} lost={!!winner && winner !== t} testId={`mecha-team-${t.teamId}`}>
        <div className="ah-team-head ms-team-head">
          <span className="ah-team-name ms-team-name">Team {t.teamId}</span>
          <span className="ms-dist" data-testid={`mecha-dist-${t.teamId}`}>{Math.round((posAt(w, now) / v.course.length) * 100)}%</span>
        </div>
        <div className="ah-crew ms-crew">
          {JOBS.map((job, k) => (
            <span key={job} className={`ah-job ms-job${due.includes(k) ? ' due' : ''}`} data-job={job} style={{ ['--job' as string]: JOB_COLORS[job], ['--job-ink' as string]: JOB_INK[job] }} data-testid={`mecha-job-${t.teamId}-${k}`}>
              <i>{JOB_SHORT[job]}</i>
              {t.crew[k].map((id) => {
                const p = game.players?.[id];
                return <span key={id} className="ah-who ms-who on" title={name(id)}><Avatar name={p?.name || id} avatar={p?.avatar} size={30} /></span>;
              })}
            </span>
          ))}
        </div>
        <div className={`ms-lean${Math.abs(lean) > 0.6 ? ' danger' : ''}${down ? ' down' : ''}`} role="img" aria-label={down ? 'It has fallen over' : `Leaning ${Math.round(Math.abs(lean) * 100)}% ${lean < 0 ? 'back' : 'forward'}`} data-testid={`mecha-lean-${t.teamId}`}>
          <span className="ms-lean-mark" style={{ left: `${50 + lean * 50}%` }} />
        </div>
        {/* what this robot is coming up to, and what it takes (never when) */}
        {t.ahead && v.stage !== 'done' && <div key={t.ahead.id} className={`ms-next ${t.ahead.kind}`} data-testid={`mecha-next-${t.teamId}`}><b>{OBSTACLE_NAMES[t.ahead.kind]}</b><span>{OBSTACLE_RECIPE[t.ahead.kind]}</span></div>}
        {word && <div key={e!.n} className="ms-word" role="status" data-testid={`mecha-word-${t.teamId}`}>{word}</div>}
      </TeamPanel>
    );
  };

  return (
    <div ref={stage} className={`ms-stage${v.stage === 'done' ? ' over' : ''}`} data-testid="mecha-stage">
      <canvas ref={canvas} className="ms-canvas" aria-label="Two giant wind-up Santas racing over the rooftops" />
      {/* too far apart for one picture: a strip each (the scene draws them; these are their labels) */}
      <div className="ms-split" aria-hidden data-testid="mecha-split">
        {v.teams.slice(0, 2).map((t, i) => <span key={t.teamId} className={`ms-strip s${i}`} style={{ ['--team' as string]: MECHA_COLORS[i] }}><b>Team {t.teamId}</b></span>)}
      </div>
      {failed && <p className="ms-nogl" role="status">This screen can't draw the rooftops in 3D: the race is in the bars.</p>}
      <ArenaHud className="ms-hud">
        {v.teams[0] && panel(v.teams[0], 0)}
        <ArenaClock className="ms-clock" testId="mecha-clock" label={v.stage === 'done' ? 'Finish' : v.stage === 'overtime' ? 'Overtime' : 'To the line'} secs={v.stage !== 'done' ? secs : null} />
        {v.teams[1] && panel(v.teams[1], 1)}
      </ArenaHud>
      {/* the course, start to finish: what is in the way, and where each robot is */}
      <div className="ms-course" data-testid="mecha-course">
        <div className="ms-course-line">
          {v.course.obstacles.map((o) => <span key={o.id} className={`ms-ob ${o.kind}`} style={{ left: pct(o.at), ...(o.width ? { width: pct(o.width) } : {}) }} />)}
          <span className="ms-flag" aria-hidden />
          {v.teams.map((t, i) => <span key={t.teamId} className="ms-runner" style={{ left: pct(posAt(t.walker, now)), ['--team' as string]: MECHA_COLORS[i] }} data-testid={`mecha-runner-${t.teamId}`}>{t.teamId}</span>)}
        </div>
      </div>
    </div>
  );
}
