// What is playing, on the console. The game itself is on the shared screen; the console is for the host's duties,
// so while a mini-game, a party game or a duel is on it shows one small card: what is on, who is in it, where it
// has got to and the clock. No stage, no wheel, no sound. The buttons that go with it are the turn panel's.
import type { ReactNode } from 'react';
import { duelPicker, UNDER } from '../core/duelgame';
import { arenaInfo } from '../core/labels';
import { partyCeremony } from '../core/minigames/ceremony';
import { nameOf } from '../core/names';
import { GAMES } from '../core/party';
import type { PartyGame } from '../core/party';
import { roomGameHow } from '../core/settings';
import type { Turn } from '../core/types';
import { useSecondsLeft, useServerNow } from '../net/hooks';
import { sharedScreenUrl } from '../net/lan';
import { arenaCeremony } from '../ui/Ceremony';
import { secsLeft } from '../ui/clock';
import { Glyphs, Icon } from '../ui/icons';
import { useDuelGame } from './DuelGameStage';
import { useHost } from './HostContext';
import { useVoteGate } from './VoteGate';

const some = (names: string[], max = 4) => (names.length <= max ? names.join(', ') : `${names.slice(0, max).join(', ')} and ${names.length - max} more`);

function Card({ title, state, clock, children, testid }: { title: ReactNode; state?: ReactNode; clock?: ReactNode; children?: ReactNode; testid: string }) {
  const { room } = useHost();
  return (
    <div className="now-playing" data-testid="now-playing" data-kind={testid}>
      <div className="np-head">
        <span className="np-title f6-disp" data-testid="np-title">{title}</span>
        {state && <span className="np-state" data-testid="np-state">{state}</span>}
        {clock != null && <span className="np-clock f6-num" data-testid="np-clock">{clock}</span>}
      </div>
      {children && <div className="np-lines">{children}</div>}
      <p className="np-screen">
        It is playing on the shared screen.{' '}
        <a href={sharedScreenUrl('', room)} target="_blank" rel="noreferrer" data-testid="np-open-screen">Open the shared screen</a>
      </p>
    </div>
  );
}

/** A mini-game on the phones (core/minigames): instructions, practice, playing, paused, over. */
export function ArenaNow() {
  const { game } = useHost();
  const now = useServerNow(500);
  const av = game.arenaView;
  if (!av) return null;
  const name = (id: string) => nameOf(game, id, 'Someone');
  const info = arenaInfo(game);
  const who = av.duelists
    ? `${name(av.duelists[0])} vs ${name(av.duelists[1])}${av.participants.length > 2 ? `, ${av.participants.length} playing` : ''}`
    : `${av.participants.length} playing`;
  const s = av.series && av.duelists ? av.series : null;
  const ready = (id: string) => !!av.briefing?.ready.includes(id) || !!game.players?.[id]?.isBot || id === av.fill?.bot?.id;   // (a short team's bot is not at the table, so the console has no player for it)
  const waiting = av.participants.filter((id) => !ready(id));
  const c = av.lifecycle === 'completed' || av.lifecycle === 'cancelled' ? arenaCeremony(game, av) : null;
  let state: string, clock: string | undefined, line: string | undefined;
  if (av.lifecycle === 'briefing') {
    state = av.briefing?.goAt ? 'Starting' : 'Instructions are up';
    clock = av.briefing?.goAt ? `${Math.max(1, secsLeft(av.briefing.goAt, now))}s` : undefined;
    line = waiting.length ? `Ready ${av.participants.length - waiting.length} of ${av.participants.length}. Waiting for ${some(waiting.map(name))} to press Ready` : 'Everyone is ready';
    // uneven teams: a bot helps the short team unless its captain sent it away (runtime.ts: arenaFill)
    if (av.fill) line += av.fill.choice === 'bot' ? `. ${av.fill.bot?.name || 'A bot'} is helping ${name(av.fill.captainId)}'s team` : `. ${name(av.fill.captainId)}'s team is playing one short`;
  } else if (av.lifecycle === 'active') {
    state = av.practice ? 'Practice round' : 'Playing';
    clock = av.practice?.endsAt ? `${secsLeft(av.practice.endsAt, now)}s` : undefined;
  } else if (av.lifecycle === 'paused') {
    state = 'Paused';
  } else {
    state = av.practice ? 'Practice over' : 'Over';
    line = c ? [c.headline, c.sub].filter(Boolean).join(' ') : av.result?.reason || (av.lifecycle === 'cancelled' ? 'Stopped' : undefined);
  }
  return (
    <Card testid="arena" title={<Glyphs>{`${info.emoji} ${info.label}`}</Glyphs>} state={state} clock={clock}>
      <p data-testid="np-who">{who}</p>
      {s && <p data-testid="np-series">Round {s.round} of {s.of}: {name(av.duelists![0])} {s.wins[av.duelists![0]] || 0}, {name(av.duelists![1])} {s.wins[av.duelists![1]] || 0}</p>}
      {line && <p data-testid="np-line">{line}</p>}
    </Card>
  );
}

/** A party game (Whack-an-Elf, Sketch-Off). */
export function PartyNow({ mg }: { mg: PartyGame }) {
  const { game } = useHost();
  const secs = useSecondsLeft(mg.phaseEndsAt);
  const g = GAMES[mg.type];
  const name = (id: string) => nameOf(game, id, 'Someone');
  const n = (mg.participants || []).length;
  const count = (o: object | undefined) => Object.keys(o || {}).length;
  const c = mg.phase === 'results' ? partyCeremony(mg, name) : null;
  const state = mg.phase === 'intro' ? (mg.awaiting ? 'Waiting for Ready' : 'Instructions are up')
    : mg.phase === 'playing' ? (mg.type === 'sketch_off' ? 'Drawing' : 'Playing')
    : mg.phase === 'voting' ? 'Voting' : 'Over';
  const line = mg.phase === 'playing' && mg.type === 'sketch_off' ? `${count(mg.submissions)} of ${n} drawings in`
    : mg.phase === 'voting' ? `${count(mg.votes)} of ${n} have voted`
    : c ? [c.headline, c.sub].filter(Boolean).join(' ') : undefined;
  const tied = mg.tiedBidders || [];
  return (
    <Card testid="party" title={<Glyphs>{`${g.emoji} ${g.label}`}</Glyphs>} state={state} clock={mg.phase !== 'results' && mg.phaseEndsAt ? `${secs}s` : undefined}>
      <p data-testid="np-who">{mg.minigameGoal === 'lab' ? `Practice: ${n} playing, nothing is won or lost` : `${n} playing${tied.length ? `. ${mg.minigameGoal === 'duel' ? 'The duel' : 'Tied'}: ${some(tied.map(name))}` : ''}`}</p>
      {mg.prompt && mg.phase !== 'intro' && <p>“{mg.prompt}”</p>}
      {line && <p data-testid="np-line">{line}</p>}
    </Card>
  );
}

/** A duel: which game (once it is known), who has called it, the pot. */
export function DuelNow() {
  const { game } = useHost();
  const t = game.currentTurn as Turn;
  const { step, choice, wheelUp, ready } = useDuelGame();
  const { status, secondsLeft, locked } = useVoteGate();
  const name = (id?: string | null) => nameOf(game, id, 'Someone');
  const picker = duelPicker(game);
  const pot = t.pot || 0, tax = t.tax || 0;
  const how = ready && choice?.kind === 'table' ? roomGameHow(game.settings, choice.name) : '';
  const title = ready && choice ? <span data-testid="duel-game-name">{choice.name}</span> : 'The duel';
  const young = picker != null && (game.players?.[picker]?.age ?? 99) < UNDER;
  const state = step === 'picker' ? `${name(picker)} is picking the duel${young ? ' · under-16 rule' : ''}` : step === 'wheel' || wheelUp ? 'The wheel is spinning'
    : choice ? (choice.via === 'wheel' ? 'The wheel picked it' : `${name(picker ?? t.defenderId)} picked it`) : undefined;
  return (
    <Card testid="duel" title={title} state={state} clock={ready && locked && status.endsAt != null ? `${secondsLeft}s` : undefined}>
      {how && <p data-testid="duel-game-how">{how}</p>}
      {ready && status.eligible.length > 0 && (
        <p data-testid="vote-gate">
          <Icon name="vote" /> {locked ? 'The table is calling it' : !status.waiting.length ? 'Votes are in' : status.accepting ? 'Voting open' : 'Voting closed'}: {status.voted.length} of {status.eligible.length}
          {status.waiting.length > 0 && status.accepting && <>. Still to call it: {some(status.waiting.map((id) => name(id)))}</>}
        </p>
      )}
      {!t.isTiebreak && <p data-duel-pot>Pot {pot + tax}{tax > 0 ? `, Santa tax ${tax}` : ''}: {pot} to the winner</p>}
    </Card>
  );
}

/** The duel's buttons: spin for a picker who cannot, close the vote, start the duel's game, or call the winner. */
export function DuelButtons({ t }: { t: Turn }) {
  const { game, send } = useHost();
  const { step, choice, ready } = useDuelGame();
  const { locked: votesPending } = useVoteGate();
  const name = (id?: string | null) => nameOf(game, id, 'Someone');
  const noContest = t.duelGameOutcome;
  const locked = !ready || (!t.isTiebreak && votesPending);
  // (not before the wheel stops; a game on the phones that could not decide hands the pick to the host)
  const app = ready && choice?.kind === 'app' && !noContest ? choice : null;
  const hint = noContest ? `${noContest.reason}: you pick the winner` : !ready ? 'First: which duel?'
    : locked ? (app ? 'The game starts once the votes are in' : 'The winner buttons unlock once the votes are in')
    : app ? `${app.name} decides it` : 'When the duel is over, pick who won';
  return (
    <div className="np-duel-acts">
      <p className="np-hint" data-testid="duel-actions-hint">{hint}</p>
      {step === 'picker' && <button className="btn btn-secondary" data-testid="host-spin" onClick={() => send({ type: 'host_spin' })}><Icon name="wheel" /> Spin the wheel for them</button>}
      {ready && !t.isTiebreak && votesPending && <button className="btn btn-secondary" data-testid="close-voting" onClick={() => send({ type: 'close_voting' })}>Close voting now</button>}
      {app ? (
        <button className="btn btn-gold" disabled={locked} data-testid="start-duel-app" onClick={() => send({ type: 'start_duel_app' })}>▶ Start {app.name}</button>
      ) : ready && (
        <div className="np-winners">
          {[t.challengerId!, t.defenderId!].map((id, i) => (
            <button key={id} className={`btn btn-duel ${i ? 'green' : 'red'}`} disabled={locked} data-testid={`${t.isTiebreak ? 'tiebreak' : 'modal'}-winner-${id}`}
              onClick={() => { if (!locked) void send({ type: 'duel_winner', id }); }}><Icon name="trophy" /> {name(id)} wins</button>
          ))}
        </div>
      )}
    </div>
  );
}

/** The last duel, in a line, for a few seconds after it is called (the shared screen has the show). */
export function LastDuelLine() {
  const { game } = useHost();
  const now = useServerNow(1000);
  const d = game.lastDuel;
  const at = typeof d?.at === 'number' ? d.at : null;
  if (!d || at == null || now > at + 12_000 || now < at) return null;
  const name = (id: string) => nameOf(game, id, 'Someone');
  return <p className="np-last" role="status" data-testid="last-duel-line"><Icon name="trophy" /> {name(d.winnerId)} beat {name(d.loserId)}{d.pot > 0 ? ` and won ${d.pot} chip${d.pot > 1 ? 's' : ''}` : ''}.</p>;
}
