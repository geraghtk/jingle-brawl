// The Great Gift Conveyor on the TV (and the host console): two factories racing. Each lane is a
// team's line (ui/conveyorFactory.tsx: the workshop, a machine per station with who works it, the toys
// rolling along, built up piece by piece), its sleigh filling up, its creature chute and its reject bin.
// The belt's speed is on show: it goes up as the team delivers. Once the game is decided, the creature
// parade comes up over both lines, one creature at a time. There is no round clock: it shows only if the
// long stop is close. Sounds on the TV only.
import { ArenaBanner } from './ArenaBanner';
import { useEffect, useRef } from 'react';
import { nameOf } from '../core/names';
import { conveyorView, paradeTurn } from '../core/minigames/conveyor/view';
import { useFrameNow } from '../net/hooks';
import { Avatar } from '../ui/avatar';
import { secsLeft } from '../ui/clock';
import { TEAM_COLORS } from '../ui/conveyor';
import { Bin, Chute, CreaturePop, FactoryLine, lostCount, ParadePanel, Sleigh, useEndFx } from '../ui/conveyorFactory';
import type { ConveyorTeamView, ConveyorView } from '../core/minigames/conveyor/view';
import { hear } from '../ui/sfx';
import '../ui/arena.css';
import '../ui/ringtoss.css';   // its clock is Ring Toss's .rt-banner (and the full-screen rules for it)
import '../ui/conveyor.css';
import '../ui/conveyorFactory.css';
import '../ui/motion.css';
import { useHost } from './HostContext';

/** The long stop's seconds come up on the screens only this close to it. */
export const LAST_SECS = 20;

export function ConveyorStage() {
  const { game, tv } = useHost();
  const v = conveyorView(game.arenaView!.view);
  const live = useFrameNow();
  const now = game.arenaView!.pausedAt ?? live;          // paused: the belts stand where they were
  // out loud: a toy on the sleigh, a creature down its chute, one in the bin, a raccoon away with one, a belt speeding up
  const heard = useRef(v.teams.map((t) => ({ d: t.delivered, r: t.rejected, s: t.stolen, l: t.level, m: t.made })));
  const key = v.teams.map((t) => `${t.delivered}.${t.rejected}.${t.stolen}.${t.level}.${t.made}`).join('|');
  useEffect(() => {
    const was = heard.current;
    heard.current = v.teams.map((t) => ({ d: t.delivered, r: t.rejected, s: t.stolen, l: t.level, m: t.made }));
    if (!tv) return;
    v.teams.forEach((t, i) => {
      const w = was[i];
      if (!w) return;
      if (t.stolen > w.s) hear('conveyor.stolen');
      else if (t.delivered > w.d) hear('conveyor.delivered', 1 + Math.min(t.delivered, 8) * 0.06);
      if (t.made > w.m) hear('conveyor.made');
      else if (t.rejected > w.r) hear('conveyor.rejected');
      if (t.level > w.l) hear('conveyor.level');
    });
  }, [key, tv]); // eslint-disable-line react-hooks/exhaustive-deps
  // the parade opens with a whoosh, and each creature steps up with a peg
  const parade = v.stage === 'parade', turn = parade && v.parade ? paradeTurn(v.parade, now) : 0;
  const paraded = useRef({ on: parade, turn });
  useEffect(() => {
    const was = paraded.current;
    paraded.current = { on: parade, turn };
    if (!tv) return;
    if (parade && !was.on) hear('conveyor.parade');
    else if (parade && turn > was.turn) hear('conveyor.paradeStep');
  }, [parade, turn, tv]);
  const secs = secsLeft(v.endsAt, now);
  const decided = v.stage === 'done' || v.stage === 'parade';
  // no round clock: the seconds show only in overtime, or when the long stop is close
  const timed = v.stage === 'overtime' || secs <= LAST_SECS;
  return (
    <div className={`cv-stage${v.parade ? ' parading' : ''}`} data-testid="conveyor-stage">
      <ArenaBanner>
        <div className={`rt-banner${!decided && timed && secs <= 10 ? ' hurry' : ''}`} data-testid="conveyor-clock">
          {decided ? (v.winner ? `Team ${v.winner} wins!` : 'Level: the host decides') : v.stage === 'overtime' ? `Overtime: first team ahead wins! ${secs}s` : timed ? `Last toys! ${secs}s · most toys wins` : `First to ${v.quota} toys wins`}
        </div>
      </ArenaBanner>
      {v.teams.map((t) => <Lane key={t.teamId} v={v} t={t} now={now} />)}
      {v.parade && <ParadePanel v={v} now={now} name={(id) => nameOf(game, id, 'Someone')} />}
    </div>
  );
}

/** One team's factory: who is on it, how fast its belt runs, the line, the sleigh, the chute and the bin. */
function Lane({ v, t, now }: { v: ConveyorView; t: ConveyorTeamView; now: number }) {
  const { game } = useHost();
  const who = (id: string) => ({ name: nameOf(game, id, 'Someone'), avatar: game.players?.[id]?.avatar });
  const end = useEndFx(t);
  const decided = v.stage === 'done' || v.stage === 'parade';
  const lost = decided && !!v.winner && v.winner !== t.teamId;
  return (
    <section className={`cv-lane${v.winner === t.teamId ? ' won' : ''}${lost ? ' lost' : ''}`} style={{ ['--team' as string]: TEAM_COLORS[t.teamId] }} data-testid={`conveyor-lane-${t.teamId}`}>
      <header className="cv-lane-head">
        <span className="cv-lane-name">Team {t.teamId}</span>
        <span className="cv-roster">
          {t.members.map((id) => <span key={id} className={`cv-mate${id === t.captainId ? ' captain' : ''}`}><Avatar name={who(id).name} avatar={who(id).avatar} size={30} />{who(id).name}{id === t.captainId && <small>captain</small>}</span>)}
        </span>
        {/* a belt eased below its opening speed (a team losing toys) says so, and lights no pips */}
        <span className={`cv-speed${t.level >= 5 ? ' hot' : ''}${t.level < 0 ? ' eased' : ''}`} aria-label={t.level < 0 ? `Belt eased ${-t.level}` : `Belt speed ${t.level + 1}`} data-testid={`conveyor-speed-${t.teamId}`}>
          {t.level < 0 ? 'Belt eased' : 'Belt speed'} {Array.from({ length: 8 }, (_, k) => <i key={k} className={k <= t.level ? 'on' : ''} />)}
        </span>
      </header>
      <div className="cv-floor">
        <FactoryLine v={v} team={t} now={now} who={who} />
        <div className="cv-end">
          <Sleigh count={t.delivered} quota={v.quota} color={TEAM_COLORS[t.teamId]} teamId={t.teamId} bump={end.delivered} />
          <div className="cv-outs">
            <Chute count={t.made} teamId={t.teamId} bump={end.made} />
            <Bin count={lostCount(t)} teamId={t.teamId} bump={end.rejected} lost={end.lost} />
          </div>
        </div>
        {end.creature && <CreaturePop key={end.creature.id} c={end.creature} />}
        {v.winner === t.teamId && !v.parade && <div className="cv-won-flag" role="status">Winners!</div>}
      </div>
    </section>
  );
}
