// North Pole Snowboard Cross, the knockout's bracket board: every round as a column of heats, every heat a box of
// its riders with how each stands (a time, through, fastest loser, out, did not start), who holds a fastest-loser
// place while a round is being ridden, and the three medals. On the shared screen it is sized in hundredths of the
// stage's 16:9 picture and fits sixteen names without scrolling; on a phone (`where: 'phone'`) it is the same data
// in one column, with the phone's own rider marked. Everything it says comes from the view and ./eventwords.
import type { CSSProperties } from 'react';
import { nameOf } from '../../core/names';
import type { EventHeatView, SnowcrossEventView } from '../../core/minigames/snowcross/view';
import type { Game, PlayerId } from '../../core/types';
import { Avatar } from '../avatar';
import { FitName } from '../FittedName';
import { fitName } from '../nameFit';
import { teamColor } from '../teamColors';
import { bestOfRestTitle, fastestLoserPlaces, heatName, MEDAL_WORDS, roundTitle, rowOutcome, stakeLine, teamTitle, timeText } from './eventwords';
import '../motion.css';
import './bracket.css';

const HEAT_CHIP: Partial<Record<EventHeatView['state'], string>> = { on_deck: 'Up next', riding: 'On the hill' };
/** A long name goes onto two smaller lines before it goes below this scale on one. */
const TWO_LINES = 0.62;

/** A name in a row: one line at the row's size, or two smaller ones for a long name; never broken mid-word. */
function RowName({ name, chars }: { name: string; chars: number }) {
  if (fitName(name, { chars, lines: 1 }).scale >= TWO_LINES) return <FitName name={name} chars={chars} lines={1} />;
  return <span className="sxb-two" style={{ fontSize: `${TWO_LINES}em` }}><FitName name={name} chars={chars / TWO_LINES} lines={2} /></span>;
}

export function Bracket(props: { event: SnowcrossEventView; game: Game; where: 'tv' | 'phone'; me?: PlayerId }): JSX.Element {
  const { event, game, where, me } = props;
  const tv = where === 'tv';
  const name = (id: PlayerId) => nameOf(game, id, 'Rider');
  const rounds = event.rounds;
  const r1 = rounds.length > 1 ? rounds[0] : null;
  // (round one sits two boxes across on the shared screen once it has three or four heats)
  const wide = tv && !!r1 && r1.heats.length > 2;
  const dense = wide && event.plan.rounds[0].heats.some((n) => n > 2);
  const lineOf = (round: number, id: PlayerId) => rounds[round].heats.flatMap((h) => h.lines || []).find((l) => l.id === id);

  const row = (round: number, heat: number, id: PlayerId, k: number, chars: number) => {
    const p = game.players?.[id], o = rowOutcome(event, round, heat, id);
    const said = !!(o.time || o.tag);
    return (
      <div key={id} className={`sxb-row is-${o.state}${id === me ? ' me' : ''}`} style={{ ['--team' as string]: teamColor(event.teamOf[id]), ['--i' as string]: k } as CSSProperties}
        data-testid={`snowcross-row-${round}-${heat}-${id}`} data-state={o.state} data-team={event.teamOf[id]} data-player={id}>
        <span className="sxb-bar" aria-hidden />
        <Avatar name={p?.name || id} avatar={p?.avatar} size={tv ? 30 : 26} />
        <span className="sxb-name"><RowName name={name(id)} chars={said ? chars * 0.6 : chars} /></span>
        {said && (
          <span className="sxb-res">
            {o.time && <b className="sxb-time">{o.time}</b>}
            {o.tag && <i className="sxb-tag">{o.tag}</i>}
          </span>
        )}
      </div>
    );
  };

  const heatBox = (round: number, heat: number, chars: number) => {
    const h = rounds[round].heats[heat], size = event.plan.rounds[round]?.heats[heat] || 2;
    // a heat that has been ridden lists its riders as they finished; before that, as they were called
    const ids = h.lines ? [...h.lines.map((l) => l.id), ...h.riders.filter((id) => !h.lines!.some((l) => l.id === id))] : h.riders;
    const chip = h.walkover ? 'Walkover' : HEAT_CHIP[h.state];
    const mine = me != null && h.riders.includes(me);
    return (
      <div key={heat} className={`sxb-heat is-${h.state}${h.state === 'on_deck' ? ' mo-pulse' : ''}${mine ? ' mine' : ''}`} data-testid={`snowcross-heat-${round}-${heat}`} data-state={h.state} data-riders={ids.length}>
        <div className="sxb-heat-head">
          <b>{heatName(rounds[round].name, heat + 1, rounds[round].heats.length)}</b>
          {chip && <span className="sxb-chip">{chip}</span>}
        </div>
        {ids.length
          ? ids.map((id, k) => row(round, heat, id, k, chars))
          : Array.from({ length: size }, (_, k) => <div key={k} className="sxb-row ghost" data-testid={`snowcross-row-${round}-${heat}-open-${k}`} data-state="open" aria-hidden><span className="sxb-bar" /><span className="sxb-blank" /><span className="sxb-blank long" /></div>)}
      </div>
    );
  };

  /** Who holds the fastest-loser places of `round` as it stands (only while the round is being ridden). */
  const rest = (round: number) => {
    const places = fastestLoserPlaces(event.plan, round);
    const open = event.at != null && event.at.round === round && !rounds[round + 1]?.heats.some((h) => h.riders.length > 0);
    if (!open || (!places && !event.bestOfRest.length)) return null;
    const slots = Math.max(places, event.bestOfRest.length);
    return (
      <div className="sxb-rest" data-testid="snowcross-best-of-rest" data-holders={event.bestOfRest.length}>
        <div className="sxb-heat-head"><b>{bestOfRestTitle(slots)}</b></div>
        {Array.from({ length: slots }, (_, k) => {
          const id = event.bestOfRest[k], p = id ? game.players?.[id] : null, l = id ? lineOf(round, id) : null;
          if (!id) return <div key={k} className="sxb-row ghost wait" data-testid={`snowcross-rest-open-${k}`}><span className="sxb-bar" /><span className="sxb-rest-none">The fastest loser so far</span></div>;
          return (
            <div key={id} className={`sxb-row is-holding${id === me ? ' me' : ''}`} style={{ ['--team' as string]: teamColor(event.teamOf[id]) } as CSSProperties} data-testid={`snowcross-rest-${id}`} data-state="holding" data-player={id}>
              <span className="sxb-bar" aria-hidden />
              <Avatar name={p?.name || id} avatar={p?.avatar} size={tv ? 30 : 26} />
              <span className="sxb-name"><RowName name={name(id)} chars={tv ? 13 : 16} /></span>
              {l?.ms != null && <span className="sxb-res"><b className="sxb-time">{timeText(l.ms)}</b></span>}
            </div>
          );
        })}
      </div>
    );
  };

  const shape = rounds.length >= 3 ? 'three' : rounds.length === 2 ? 'two' : 'one';
  return (
    <div className={`sxb sxb-${where}${dense ? ' dense' : ''}`} data-testid="snowcross-bracket" data-where={where} data-shape={shape} data-entrants={Object.keys(event.teamOf).length}>
      <div className="sxb-teams" data-testid="snowcross-bracket-teams">
        {event.teams.map((t) => (
          <span key={t.teamId} className="sxb-team" style={{ ['--team' as string]: teamColor(t.teamId) } as CSSProperties} data-testid={`snowcross-bracket-team-${t.teamId}`}>
            <i aria-hidden /><FitName name={teamTitle(name(t.captainId))} chars={tv ? 26 : 18} lines={1} inline />
            <small>{t.memberIds.length} {t.memberIds.length === 1 ? 'rider' : 'riders'}</small>
          </span>
        ))}
      </div>
      <div className="sxb-cols">
        {rounds.map((r, round) => {
          const across = wide && round === 0;
          return (
            <section key={r.name} className={`sxb-round r-${r.name}${across ? ' across' : ''}${event.at?.round === round ? ' now' : ''}`} data-testid={`snowcross-round-${r.name}`} data-heats={r.heats.length}>
              <header className="sxb-round-head"><b>{roundTitle(r.name, r.heats.length)}</b><span>{stakeLine(event.plan, round)}</span></header>
              <div className="sxb-heats">
                {r.heats.map((_h, heat) => heatBox(round, heat, tv ? (across ? 19 : rounds.length === 1 ? 26 : 20) : 22))}
                {rest(round)}
              </div>
            </section>
          );
        })}
        <section className="sxb-round r-medals" data-testid="snowcross-medals">
          <header className="sxb-round-head"><b>Medals</b><span>{event.podium?.length ? 'The podium' : 'Three to win'}</span></header>
          <div className="sxb-heats">
            <div className="sxb-heat sxb-podium">
              {MEDAL_WORDS.map((medal, k) => {
                const id = event.podium?.[k], p = id ? game.players?.[id] : null;
                return (
                  <div key={medal} className={`sxb-row sxb-medal m-${medal}${id ? '' : ' ghost'}${id && id === me ? ' me' : ''}`} style={id ? ({ ['--team' as string]: teamColor(event.teamOf[id]) } as CSSProperties) : undefined}
                    data-testid={`snowcross-medal-${medal}`} data-state={id ? medal : 'open'} data-player={id || ''}>
                    <span className="sxb-disc" aria-hidden>{k + 1}</span>
                    {id ? <><Avatar name={p?.name || id} avatar={p?.avatar} size={tv ? 30 : 26} /><span className="sxb-name"><RowName name={name(id)} chars={tv ? 11 : 18} /></span></>
                      : <span className="sxb-medal-word">{medal}</span>}
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
