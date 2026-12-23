// Defenders and remaining presents for both teams above the shared village.
import { fillInId, isBot } from '../core/bots';
import { nameOf } from '../core/names';
import { charged, chargeOf, defenderArt } from '../core/minigames/engines/paths';
import { protoClock, protoView, TEAM_NAMES } from '../core/minigames/towerproto/view';
import type { ProtoTeamView } from '../core/minigames/towerproto/view';
import { useFrameNow } from '../net/hooks';
import { ArenaClock, ArenaHud, TeamPanel } from '../ui/ArenaHud';
import { secsLeft } from '../ui/clock';
import { hear } from '../ui/sfx';
import { useNewEvents, useStageSound } from '../ui/useHeard';
import { SIDE_COLORS } from '../ui/teamColors';
import '../ui/arena.css';
import '../ui/towerproto.css';
import { useHost } from './HostContext';
import { VillageField } from './VillageField';

export function TowerProtoStage() {
  const { game, tv } = useHost();
  const live = useFrameNow();
  const av = game.arenaView!;
  const now = av.pausedAt ?? live;                       // paused: the field stands as it was
  const v = protoView(av.view);
  const f = v.field, p = v.rules;
  const fnow = protoClock(v, now);
  const over = v.stage === 'done';
  const name = (id: string) => nameOf(game, id, 'Someone');
  const winner = over ? v.teams.find((t) => t.teamId === v.winner) : null;

  // out loud on the shared screen: each new thing once, the Green elves' a little lower (the start is ArenaStage's)
  useNewEvents([f.events], {
    on: tv,
    onEach: (e) => {
      const pitch = e.side === 0 ? 1 : 0.84;
      if (e.kind === 'wave') hear('towers.wave');
      else if (e.kind === 'leak') hear('towers.leak', pitch);   // a present is stolen
      else if (e.kind === 'died') hear('towers.died', pitch);
      else if (e.kind === 'big') hear('towers.big', e.pair ? pitch * 0.7 : pitch);   // (two together land deeper)
      else if (e.kind === 'sent') hear('towers.sent', pitch);
    },
  });
  useStageSound(v.stage as string, tv, (_was, stage) => { if (stage === 'done') hear('game.win'); else if (stage === 'sudden') hear('game.overtime'); });

  const panel = (t: ProtoTeamView, i: number) => {
    const s = f.sides[i], lives = Math.max(0, s.lives);
    return (
      <TeamPanel className="tp-team" side={i === 0 ? 'left' : 'right'} color={SIDE_COLORS[i]} won={winner === t} lost={!!winner && winner !== t} testId={`tp-team-${t.teamId}`}>
        <div className="ah-team-head tp-team-head">
          <span className="ah-team-name">{TEAM_NAMES[i]}</span>
          <span className="tp-presents" role="img" aria-label={`${lives} of ${p.lives} presents`} data-testid={`tp-presents-${t.teamId}`}>
            <span className="tp-boxes" aria-hidden>{Array.from({ length: p.lives }, (_, k) => <i key={k} className={k < lives ? 'on' : ''} />)}</span>
            <b>{lives}</b>
          </span>
        </div>
        <div className="ah-crew tp-crew">
          {t.members.map((id) => {
            const elf = f.shooters.find((s) => s.id === id), kind = elf?.character || 'elf', full = !over && !!elf && charged(elf, p);
            return (
              <span key={id} className={`ah-job tp-job${s.active.includes(id) ? '' : ' away'}`} data-testid={`tp-member-${id}`}>
                <span className={`ah-who on${full ? ' tp-full' : ''}`} title={name(id)}><img className="tp-portrait" src={defenderArt(kind, i)} alt={kind} /></span>
                <i>{name(id)}<span className="tp-charge" aria-hidden><span style={{ width: `${(elf ? chargeOf(elf, p) : 0) * 100}%` }} /></span></i>
              </span>
            );
          })}
        </div>
      </TeamPanel>
    );
  };

  return (
    <div className={`tp-stage village${over ? ' over' : ''}`} data-testid="tp-stage">
      <ArenaHud className="tp-hud">
        {v.teams[0] && panel(v.teams[0], 0)}
        <ArenaClock className="tp-clock" testId="tp-clock" labelTestId="tp-wave" hurryAt={10} secs={v.stage === 'running' && secsLeft(v.endsAt, now) <= 20 ? secsLeft(v.endsAt, now) : null}
          label={over ? 'Game over' : v.stage === 'sudden' ? 'Sudden death' : f.wave ? `Wave ${f.wave}` : 'Here they come'}
          after={v.stage === 'sudden' ? <span className="tp-sudden" data-testid="tp-sudden">The next present taken decides</span> : null} />
        {v.teams[1] && panel(v.teams[1], 1)}
      </ArenaHud>
      <div className="tp-fieldwrap">
        <VillageField f={f} p={p} now={now} fnow={fnow} over={over} name={name} bot={(id) => isBot(game, id) || id === fillInId(game)} startedAt={v.startedAt} />
      </div>
    </div>
  );
}
