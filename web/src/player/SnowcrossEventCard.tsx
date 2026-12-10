// North Pole Snowboard Cross's team knockout on a phone: every moment of the event that is not the ride itself.
// A rider on the hill gets the controller (SnowcrossCard.tsx); everyone else a status card (on deck, the heat
// after, waiting, holding a fastest-loser place, through, out, their heat's result) over the compact bracket. The
// words are ui/snowcross/phonewords.ts, from the view alone; the bracket is ui/snowcross/Bracket.tsx.
// `SnowcrossPhoneCard` is the game's phone card: the duel's controller, or this.
import { useEffect, useRef } from 'react';
import { nameOf } from '../core/names';
import type { PlayerId } from '../core/types';
import { snowcrossView } from '../core/minigames/snowcross/view';
import type { SnowcrossEventView, SnowcrossView } from '../core/minigames/snowcross/view';
import { useServerNow } from '../net/hooks';
import { Avatar } from '../ui/avatar';
import { arenaPress } from '../ui/arenaPhone';
import { secsLeft } from '../ui/clock';
import { Icon } from '../ui/icons';
import type { IconName } from '../ui/icons';
import { Bracket } from '../ui/snowcross/Bracket';
import { cardOf, heatHeading, lookToSend, phoneWords, raceNo, teamName } from '../ui/snowcross/phonewords';
import type { CardKind } from '../ui/snowcross/phonewords';
import { lookKey, lookPicked, myLook, setWantsSlider, wantsSlider } from '../ui/snowcross/Wardrobe';
import { buzz } from '../ui/sound';
import { teamColor } from '../ui/teamColors';
import { startTilt } from '../ui/tilt';
import { LeanGauge, SnowcrossCard, useLean } from './SnowcrossCard';
import { usePlayer } from './PlayerContext';
import '../ui/arenaPhone.css';
import '../ui/motion.css';
import '../ui/snowcross/snowcross.css';
import '../ui/snowcross/eventcard.css';

/** The game's phone card: the knockout's cards when the view carries the event, else the duel's controller. */
export function SnowcrossPhoneCard() {
  const { game } = usePlayer();
  return snowcrossView(game.arenaView!.view).event ? <SnowcrossEventCard /> : <SnowcrossCard />;
}

const ICON: Record<CardKind, IconName> = {
  ride: 'snowboard', on_deck: 'snowboard', next: 'snowboard', waiting: 'wait', holding: 'wait', missed: 'sad',
  result: 'snowboard', through: 'check', lucky: 'zap', out: 'eye', done: 'medal', watch: 'eye',
};

/** A heat's riders in lane order: face, name, team colour; this phone's own rider marked. */
function HeatRiders({ ev, riders, me, lanes, testid }: { ev: SnowcrossEventView; riders: PlayerId[]; me: PlayerId; lanes?: boolean; testid: string }) {
  const { game } = usePlayer();
  return (
    <ol className={`sx-ev-riders n${riders.length}`} data-testid={testid}>
      {riders.map((id, i) => {
        const p = game.players?.[id];
        return (
          <li key={id} className={`mo-up${id === me ? ' me' : ''}`} style={{ ['--i' as string]: i, ['--rider' as string]: teamColor(ev.teamOf[id] || 'A') }} data-rider={id}>
            <Avatar name={p?.name || id} avatar={p?.avatar} size={40} />
            <b className="sx-ev-rider-name">{id === me ? 'You' : nameOf(game, id, 'Someone')}</b>
            {lanes && <small className="sx-ev-lane">Lane {i + 1}</small>}
          </li>
        );
      })}
    </ol>
  );
}

/** Where a phone that steers by tilt still needs a tap to switch it on (an iPhone): a button for it, well before the gate. */
function TiltSwitch({ lean }: { lean: ReturnType<typeof useLean> }) {
  if (lean.byTilt || wantsSlider() || lean.tilt.state !== 'tap') return null;
  return (
    <button type="button" className="sx-ev-tilt mo-nudge" data-testid="snowcross-tilt-on" onClick={() => { setWantsSlider(false); void startTilt(true); }}>
      Tap to steer by tilting
    </button>
  );
}

export function SnowcrossEventCard() {
  const { game, me, send } = usePlayer();
  const v: SnowcrossView = snowcrossView(game.arenaView!.view);
  const ev = v.event!;
  const instance = game.arenaView!.instanceId;
  const name = (id: PlayerId) => nameOf(game, id, 'Someone');
  const card = cardOf(v, me);
  const words = phoneWords(v, me, name);
  const now = useServerNow(250);
  // on deck, the lean is live: a rider holds the phone level (or sets the slider) before the gate, and the room keeps it for the drop
  const lean = useLean(card === 'on_deck' && v.stage === 'board');

  // called to the gate: one buzz, once a heat
  const buzzed = useRef('');
  const heatKey = ev.at ? `${instance}|${ev.at.round}.${ev.at.heat}` : '';
  useEffect(() => {
    if (card !== 'on_deck' || buzzed.current === heatKey) return;
    buzzed.current = heatKey;
    buzz([60, 80, 60]);
  }, [card, heatKey]);
  // tilt, tried quietly as soon as this phone has a ride to come and nothing has tried it yet (the briefing's wardrobe
  // usually has): a phone that needs a tap for it (an iPhone) shows a button for it, long before its gate
  const ridesAgain = card === 'on_deck' || card === 'next' || (card !== 'out' && !!v.my?.heat);
  useEffect(() => { if (ridesAgain && lean.tilt.state === 'off') void startTilt(false); }, [ridesAgain]); // eslint-disable-line react-hooks/exhaustive-deps

  // the look this phone chose, if the room has another (a choice made as the briefing closed, a phone that missed
  // a send): told once per look, never on a ride, never once the event is over, and never a look not chosen here
  const roomLook = ev.allLooks[me];
  const roomKey = roomLook ? lookKey(roomLook) : '';
  const lookSent = useRef('');
  useEffect(() => {
    const mine = lookKey(myLook());
    if (!lookToSend({ card, picked: lookPicked(), mine: `${instance}|${mine}`, room: `${instance}|${roomKey}`, sent: lookSent.current })) return;
    lookSent.current = `${instance}|${mine}`;
    void arenaPress(send, { kind: 'look', look: myLook() });
  }, [roomKey, card, instance]); // eslint-disable-line react-hooks/exhaustive-deps

  if (card === 'ride') return <SnowcrossCard title={words.head} stake={words.stake} color={teamColor(v.my?.team || 'A')} />;

  const team = v.my?.team || ev.teamOf[me];
  const color = team ? teamColor(team) : '#1d2a3a';
  const left = secsLeft(v.stageEndsAt, now);
  const onNow = ev.at ? ev.rounds[ev.at.round]?.heats[ev.at.heat] : undefined;
  const mine = v.my?.heat ? ev.rounds[v.my.heat.round]?.heats[v.my.heat.heat] : undefined;
  const riders = card === 'on_deck' ? v.order.filter(Boolean) : card === 'next' || card === 'waiting' ? mine?.riders || [] : card === 'watch' || card === 'missed' ? onNow?.riders || [] : [];
  const watching = card === 'watch' || card === 'done';
  return (
    <div className={`ap sx-ev${watching ? ' watching' : ''}`} style={{ ['--team' as string]: color }} data-testid="snowcross-event-card" data-status={card}>
      <div className="ap-bar">
        <span className="ap-pill" data-testid="snowcross-team">{team ? teamName(ev, team, name) : 'Watching'}</span>
        <span className="ap-mid" data-testid="snowcross-heat-on">{card === 'done' ? 'The podium' : heatHeading(ev)}</span>
        <span className="ap-clock" data-testid="snowcross-race-no">{card === 'done' ? 'Over' : raceNo(ev) || 'Knockout'}</span>
      </div>
      <div className="sx-ev-body">
        <section key={`${card}|${heatKey}`} className={`sx-ev-hero is-${card}`} data-testid={`snowcross-status-${card}`} data-status={card} aria-live="polite">
          <span className="sx-ev-icon mo-pop" aria-hidden><Icon name={ICON[card]} /></span>
          <h2 className="sx-ev-head mo-pop" data-testid="snowcross-head">{words.head}</h2>
          {card === 'on_deck' && (
            <div className={`sx-ev-count${left <= 3 ? ' soon' : ''}`} role="timer" data-testid="snowcross-gate-count" data-secs={left}>
              <b key={left} className="mo-bump">{left}</b><span>to the gate</span>
            </div>
          )}
          {words.sub && <p className="sx-ev-sub mo-up" data-testid="snowcross-sub">{words.sub}</p>}
          {riders.length > 0 && <HeatRiders ev={ev} riders={riders} me={me} lanes={card === 'on_deck'} testid={`snowcross-riders-${card}`} />}
          {card === 'on_deck' && (
            <div className="sx-ev-lean" data-testid="snowcross-lean">
              <LeanGauge lean={lean} />
              <TiltSwitch lean={lean} />
            </div>
          )}
          {card !== 'on_deck' && ridesAgain && <TiltSwitch lean={lean} />}
          {words.stake && <p className="sx-ev-stake mo-up" data-testid="snowcross-stake">{words.stake}</p>}
          {words.next && <p className="sx-ev-next mo-up" data-testid="snowcross-next">{words.next}</p>}
        </section>
        <div className="sx-ev-bracket" data-testid="snowcross-phone-bracket">
          <Bracket event={ev} game={game} where="phone" me={me} />
        </div>
      </div>
    </div>
  );
}
