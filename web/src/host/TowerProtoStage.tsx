// Elf Tower Wars on the shared screen: the top bar (each team's presents, what is queued to walk at it, every
// player's purse, the clock) floating over the field, which is Santa's village (VillageField).
import { nameOf } from '../core/names';
import { incoming } from '../core/minigames/engines/paths';
import { protoClock, protoView, TEAM_NAMES } from '../core/minigames/towerproto/view';
import type { ProtoTeamView } from '../core/minigames/towerproto/view';
import { useFrameNow } from '../net/hooks';
import { ArenaClock, ArenaHud, TeamPanel } from '../ui/ArenaHud';
import { Avatar } from '../ui/avatar';
import { secsLeft } from '../ui/clock';
import { play } from '../ui/sound';
import { useNewEvents, useStageSound } from '../ui/useHeard';
import { SIDE_COLORS } from '../ui/teamColors';
import '../ui/arena.css';
import '../ui/towerproto.css';
import { useHost } from './HostContext';
import { VillageField } from './VillageField';

/** What a toy is called on a screen, one and many. */
export const TOY_WORDS: Record<string, [string, string]> = { mouse: ['mouse', 'mice'], soldier: ['soldier', 'soldiers'], brute: ['brute', 'brutes'] };
/** "4 mice, 1 brute" (nothing: an empty string). */
export const toyList = (kinds: Record<string, number>) => Object.entries(kinds).map(([k, n]) => `${n} ${(TOY_WORDS[k] || [k, k])[n === 1 ? 0 : 1]}`).join(', ');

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
      if (e.kind === 'wave') play('horn', 1, 0.7);
      else if (e.kind === 'leak') { play('thud', 0.7 * pitch); play('clank', 0.7 * pitch); }   // a present is stolen
      else if (e.kind === 'died') play('tick', 0.6 * pitch, 0.6);
      else if (e.kind === 'big') { play('whoosh', 0.7 * pitch); play('thud', 0.9 * pitch, 0.7); }
      else if (e.kind === 'level') play('right', pitch);
      else if (e.kind === 'sent') play('pass', 1.2 * pitch);
      else if (e.kind === 'hop') play('peg', pitch, 0.5);
    },
  });
  useStageSound(v.stage as string, tv, (_was, stage) => { if (stage === 'done') play('fanfare'); else if (stage === 'sudden') play('bell'); });

  const panel = (t: ProtoTeamView, i: number) => {
    const s = f.sides[i], lives = Math.max(0, s.lives), next = toyList(incoming(f, i, p));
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
            const pl = game.players?.[id];
            return (
              <span key={id} className={`ah-job tp-job${s.active.includes(id) ? '' : ' away'}`} data-testid={`tp-member-${id}`}>
                <span className="ah-who on" title={name(id)}><Avatar name={pl?.name || id} avatar={pl?.avatar} size={30} /></span>
                {t.members.length <= 3 && <i>{name(id)}</i>}
                <b className="tp-purse" data-testid={`tp-purse-${id}`}>{Math.floor(s.purses[id] || 0)}</b>
              </span>
            );
          })}
        </div>
        <div className="tp-incoming" data-testid={`tp-incoming-${t.teamId}`}>Incoming: {next || 'nothing extra'}</div>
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
        <VillageField game={game} f={f} p={p} now={now} fnow={fnow} over={over} name={name} />
      </div>
    </div>
  );
}
