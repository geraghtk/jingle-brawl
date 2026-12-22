// Mecha Santa Mayhem on a phone: the buttons for your job on your team's robot, and nothing else (eyes
// on the TV, thumbs on the phone). A leg: STEP and JUMP. The balance: push left, push right. The arms:
// SMASH and GRAB. Every button works whenever it is pressed and nothing here says when to press it
// (Kevin, 2026-11-22: being told when was boring; the game is the team calling it out), so a button
// never lights up, changes or counts down: the phone only says what has just happened to the robot.
// A small team has two jobs each: both are on the screen. The phone only says what was pressed; the
// room decides what the robot did.
import { ArenaWatch } from '../ui/ArenaWatch';
import { nameOf } from '../core/names';
import { posAt } from '../core/minigames/engines/walker';
import { JOBS, JOB_NAMES, mechaView, NEEDS } from '../core/minigames/mecha/view';
import { useArenaNow } from '../net/hooks';
import { arenaPress, teamOutcome, useOnChange } from '../ui/arenaPhone';
import { BUSY_WORDS, MECHA_COLORS, OBSTACLE_NAMES, OBSTACLE_RECIPE, JOB_COLORS, JOB_INK } from '../ui/mecha/look';
import { buzz } from '../ui/sound';
import { hear } from '../ui/sfx';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/motion.css';
import '../ui/mecha.css';

export function MechaCard() {
  const { game, me, send } = usePlayer();
  const av = game.arenaView!;
  const v = mechaView(av.view);
  const now = useArenaNow(av, 80);                       // paused: the race stands as it was
  const name = (id: string) => nameOf(game, id, 'Someone');
  const ti = v.teams.findIndex((t) => t.teamId === v.myTeam);
  const team = ti >= 0 ? v.teams[ti] : null;
  const other = ti >= 0 ? v.teams[ti === 0 ? 1 : 0] : null;
  const w = team?.walker;

  // my robot came to grief: the phone thumps
  useOnChange(w?.slips ?? 0, (n, was) => {
    if (n > was) { buzz(w?.busy === 'topple' ? [200, 80, 200] : [70, 40, 70]); hear(w?.busy === 'topple' ? 'mecha.youToppled' : 'mecha.youSlipped'); }
  });

  const press = (action: Record<string, unknown>) => { void arenaPress(send, action, { buzzMs: 15 }); };

  if (!team || !w || !other) {
    return (
      <ArenaWatch testid="mecha-card" title="Mecha Santa Mayhem" line="Watch the shared screen: two teams, two giant workshop loaders, one finish line." />
    );
  }

  const running = v.stage !== 'done';
  const busy = w.busy && now < w.busyUntil ? w.busy : undefined;
  const mine = (v.myJobs || []).slice().sort((a, b) => a - b);
  const sharing = (k: number) => team.crew[k].filter((id) => id !== me).map(name).join(' and ');
  const ahead = posAt(w, now) - posAt(other.walker, now);
  const outcome = v.stage === 'done' ? teamOutcome(v.winner, team.teamId) : null;

  // what has just happened to the robot, never what to press next: that is for the team to call out
  const word = outcome ? outcome.text : busy ? BUSY_WORDS[busy] : '';

  // what the robot is coming up to, on the phones whose parts it takes: what it is and what it needs, never when.
  // No pad lights up or changes for it (the timing is for the team to call out).
  const next = running && !busy && team.ahead && NEEDS[team.ahead.kind].some((k) => mine.includes(k)) ? team.ahead : null;

  const pad = (id: string, cls: string, big: string, label: string, action: Record<string, unknown>, job?: string) => (
    <button key={id} type="button" className={`ms-pad live ${cls}`} disabled={!running} aria-label={label} data-testid={id}
      onPointerDown={(e) => { e.preventDefault(); press(action); }}>
      {job && <span className="ms-pad-job">{job}</span>}
      <span className="ms-pad-big">{big}</span>
    </button>
  );
  // each job's buttons are that job's colour, always: the same colour its part of the robot glows on the shared screen
  const jobStyle = (k: number) => ({ ['--job' as string]: JOB_COLORS[JOBS[k]], ['--job-ink' as string]: JOB_INK[JOBS[k]] });
  const shared = (k: number) => (sharing(k) ? ` · with ${sharing(k)}` : '');
  const leg = (k: 0 | 1) => (
    <div key={k} className="ms-leg" style={jobStyle(k)} data-job={JOBS[k]}>
      {pad(`mecha-leg-${k}`, 'leg', 'STEP', `${JOB_NAMES[JOBS[k]]}: step`, { kind: 'step', leg: k }, `${JOB_NAMES[JOBS[k]]}${shared(k)}`)}
      {pad(`mecha-jump-${k}`, 'jump', 'JUMP', `${JOB_NAMES[JOBS[k]]}: jump`, { kind: 'jump', leg: k })}
    </div>
  );
  const balance = () => (
    <div key="balance" className="ms-balance" style={jobStyle(2)} data-job="balance" data-testid="mecha-balance">
      <span className="ms-pad-job">Balance{shared(2)}</span>
      <div className="ms-balance-pads">
        {pad('mecha-lean-left', 'lean', '◀', 'Push it left', { kind: 'lean', dir: -1 })}
        {pad('mecha-lean-right', 'lean', '▶', 'Push it right', { kind: 'lean', dir: 1 })}
      </div>
    </div>
  );
  const arms = () => (
    <div key="arms" className="ms-arms" style={jobStyle(3)} data-job="arms">
      {pad('mecha-smash', 'arm smash', 'SMASH', 'Arms: smash', { kind: 'smash' }, `Arms${shared(3)}`)}
      {pad('mecha-grab', 'arm grab', 'GRAB', 'Arms: grab', { kind: 'grab' })}
    </div>
  );

  return (
    <div className={`ap ms-controller jobs-${mine.length}${running ? '' : ' waiting'}`} style={{ ['--team' as string]: MECHA_COLORS[ti] }} data-testid="mecha-card">
      <div className="ap-bar">
        <span className="ap-pill" data-testid="mecha-my-team">Team {team.teamId} · {mine.map((k) => JOB_NAMES[JOBS[k]]).join(' + ')}</span>
        <span className={`ms-gap${ahead >= 0 ? ' ahead' : ''}`} data-testid="mecha-ahead">{Math.abs(ahead) < 0.5 ? 'Neck and neck' : ahead > 0 ? 'Ahead' : 'Behind'}</span>
      </div>
      <div className={`ap-word ms-phone-word${outcome ? ` ${outcome.cls}` : ''}`} aria-live="polite" data-testid="mecha-word">{word || 'Watch the shared screen and call it out!'}</div>
      <div className="ms-phone-slot">{next && <div key={next.id} className={`ms-phone-next ${next.kind}`} role="status" data-testid="mecha-next"><b>{OBSTACLE_NAMES[next.kind]}</b><span>{OBSTACLE_RECIPE[next.kind]}</span></div>}</div>
      <div className="ms-pads">
        {mine.map((k) => (k <= 1 ? leg(k as 0 | 1) : k === 2 ? balance() : arms()))}
      </div>
    </div>
  );
}
