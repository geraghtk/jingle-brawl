// North Pole Snowboard Cross on the shared screen (and the host console): the hill in 3D (ui/snowcross/scene3d,
// loaded when the game starts), and over it who is racing, how fast, how far apart, the course from start to
// finish with every rider on it, the start lights, and how each press of Jump went. Sounds on the shared screen only.
// The duel is two riders in their sides' colours. The team knockout is heat after heat of two to four: between
// heats the bracket board with the call for the heat on deck (ui/snowcross/Bracket.tsx), on the hill a plate, a
// bib and a name tag for every lane (the tag also says how a press of Jump went), a panel for every pack of riders when the field breaks up, and after each
// heat its result. The ending is the shared one (ui/Ceremony.tsx).
import { useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import { flushSync } from 'react-dom';
import { metres } from '../core/minigames/snowcross/event';
import { courseOf } from '../core/minigames/snowcross/course';
import type { SnowcrossEventView, SnowcrossView } from '../core/minigames/snowcross/view';
import { nameOf } from '../core/names';
import type { Game, PlayerId } from '../core/types';
import { useServerNow, useServerOffset } from '../net/hooks';
import { Avatar } from '../ui/avatar';
import { secsLeft } from '../ui/clock';
import { FitName } from '../ui/FittedName';
import { Bracket } from '../ui/snowcross/Bracket';
import { heatTitle, placeWord, resultNotes, rowOutcome, stakeLine, teamTitle, thenLine, timeText } from '../ui/snowcross/eventwords';
import { bibLanes, bibOf, drawnPanes, dressedView, kmh, LANE_PITCH, leadsAlone, LEVEL_M, packTags, panesKey, platePlaces, POP_WORDS } from '../ui/snowcross/fx';
import type { PackPane } from '../ui/snowcross/fx';
import { hear } from '../ui/sfx';
import { SIDE_COLORS, teamColor } from '../ui/teamColors';
import { useNewEvents, useStageSound } from '../ui/useHeard';
import { useScene3d } from '../ui/useScene3d';
import '../ui/arena.css';
import '../ui/motion.css';
import '../ui/snowcross/snowcross.css';
import '../ui/snowcross/eventstage.css';
import { useHost } from './HostContext';

const WORD_MS = 1200;
const css = (vars: Record<string, string | number>) => vars as CSSProperties;

/** A rider's team, by its captain, in the team's colour. */
function TeamChip({ game, event, id }: { game: Game; event: SnowcrossEventView; id: PlayerId }) {
  const team = event.teamOf[id], captain = event.teams.find((t) => t.teamId === team)?.captainId;
  return <span className="sxe-team" style={css({ '--team': teamColor(team) })} data-team={team}><FitName name={teamTitle(nameOf(game, captain, 'Rider'))} chars={15} lines={1} min={0.55} /></span>;
}

/** The knockout's panels, over the hill the scene draws in them. `panes` is the list the scene drew this frame
 *  (`drawnPanes`: the same rectangles, order and riders, by index on the hill), `bibs` each rider's bib lane. A
 *  rider alone has their panel edged in their bib; a panel shared is edged in white (ink is a bib), and the name
 *  tags over the riders say who is in it. */
export function PackPanes({ panes, bibs }: { panes: readonly PackPane[]; bibs: readonly number[] }) {
  return (
    <div className="sxe-panes" aria-hidden data-testid="snowcross-panes" data-n={panes.length}>
      {panes.map((pane, k) => {
        const lanes = pane.riders.map((i) => bibs[i] ?? i);
        return (
          <span key={k} className={`sxe-pane${lanes.length > 1 ? ' shared' : ''}`} data-testid={`snowcross-pane-${k}`} data-riders={lanes.join(',')}
            style={css({ left: `${pane.x * 100}%`, top: `${pane.y * 100}%`, width: `${pane.w * 100}%`, height: `${pane.h * 100}%`, '--bib': lanes.length > 1 ? '#fff' : bibOf(lanes[0] ?? 0).hex })} />
        );
      })}
    </div>
  );
}

/** Between heats: the call for the heat on deck over the whole bracket. */
function Board({ game, v, event, now }: { game: Game; v: SnowcrossView; event: SnowcrossEventView; now: number }) {
  const at = event.at, heat = at ? event.rounds[at.round]?.heats[at.heat] : undefined;
  const called = heat?.riders ?? [];
  const first = !event.rounds.some((r) => r.heats.some((h) => h.state === 'done'));
  const secs = secsLeft(v.stageEndsAt, now);
  const name = (id: PlayerId) => nameOf(game, id, 'Rider');
  return (
    <div className="sxe-board mo-fade" data-testid="snowcross-board" data-opening={first ? '1' : '0'}>
      {at && (
        <div key={`${at.round}.${at.heat}`} className="sxe-next" data-testid="snowcross-upnext" data-riders={called.length}>
          <div className="sxe-next-what">
            <span className="sxe-kicker">{first ? 'First up' : 'Up next'}</span>
            <b className="sxe-next-title" data-testid="snowcross-heat-title">{heatTitle(event.roundName, event.heatNo, event.heatsInRound)}</b>
            <span className="sxe-next-stake" data-testid="snowcross-stake">{stakeLine(event.plan, at.round)}</span>
          </div>
          <div className="sxe-next-riders">
            {called.map((id, lane) => {
              const p = game.players?.[id], bib = bibOf(lane);
              return (
                <div key={id} className="sxe-caller mo-pop" style={css({ '--bib': bib.hex, '--bib-ink': bib.ink, '--i': lane })} data-testid={`snowcross-upnext-rider-${lane}`} data-player={id} data-bib={bib.name}>
                  <span className="sxe-caller-face"><Avatar name={p?.name || id} avatar={p?.avatar} size={72} /><i className="sxe-bibno">{lane + 1}</i></span>
                  <span className="sxe-caller-name"><FitName name={name(id)} chars={called.length > 2 ? 12 : 15} lines={2} /></span>
                  <TeamChip game={game} event={event} id={id} />
                </div>
              );
            })}
          </div>
          <div className="sxe-next-when">
            <span className={`sxe-clock${secs <= 3 ? ' mo-hurry' : ''}`} data-testid="snowcross-call-clock"><small>To the gate</small><b className="f6-num">{secs}</b></span>
            <span className="sxe-then" data-testid="snowcross-then">{thenLine(event, name)}</span>
          </div>
        </div>
      )}
      <div className="sxe-board-body"><Bracket event={event} game={game} where="tv" /></div>
    </div>
  );
}

/** A heat's result, over the hill as the race left it. */
function Result({ game, event }: { game: Game; event: SnowcrossEventView }) {
  const at = event.at;
  const heat = at ? event.rounds[at.round]?.heats[at.heat] : undefined;
  if (!at || !heat?.lines?.length) return null;
  const name = (id: PlayerId) => nameOf(game, id, 'Rider');
  const notes = resultNotes(event, at.round, at.heat, name);
  return (
    <div className="sxe-over mo-fade"><div className="sxe-result mo-pop" role="status" data-testid="snowcross-result" data-walkover={heat.walkover ? '1' : '0'}>
      <div className="sxe-result-head"><b>{heatTitle(event.roundName, event.heatNo, event.heatsInRound)}</b><span>{heat.walkover ? 'Walkover' : 'Result'}</span></div>
      <div className="sxe-result-rows">
        {heat.lines.map((l, k) => {
          const p = game.players?.[l.id], o = rowOutcome(event, at.round, at.heat, l.id);
          const lane = heat.riders.indexOf(l.id), bib = bibOf(lane < 0 ? k : lane);
          const ride = l.ms != null ? timeText(l.ms) : l.dns ? 'did not start' : heat.walkover ? '' : metres(l.m);
          return (
            <div key={l.id} className={`sxe-line is-${o.state} mo-up`} style={css({ '--i': k + 1, '--bib': bib.hex, '--bib-ink': bib.ink, '--team': teamColor(event.teamOf[l.id]) })}
              data-testid={`snowcross-result-row-${k}`} data-state={o.state} data-player={l.id} data-place={l.place}>
              <b className="sxe-line-place">{l.dns ? '' : placeWord(l.place)}</b>
              <span className="sxe-line-face"><Avatar name={p?.name || l.id} avatar={p?.avatar} size={48} /><i className="sxe-bibno">{(lane < 0 ? k : lane) + 1}</i></span>
              <span className="sxe-line-who"><span className="sxe-line-name"><FitName name={name(l.id)} chars={24} lines={1} /></span><TeamChip game={game} event={event} id={l.id} /></span>
              <b className="sxe-line-ride f6-num">{ride}</b>
              <span className="sxe-line-tag">{o.state === 'dns' ? '' : o.tag}</span>
            </div>
          );
        })}
      </div>
      {notes.length > 0 && <div className="sxe-notes" data-testid="snowcross-result-notes">{notes.map((n, k) => <p key={n} className="mo-up" style={css({ '--i': heat.lines!.length + 1 + k })}>{n}</p>)}</div>}
    </div></div>
  );
}

export function SnowcrossStage() {
  const { game, tv } = useHost();
  const offset = useServerOffset();
  const ticking = useServerNow(100);
  const av = game.arenaView!;
  const now = av.pausedAt ?? ticking;
  const v = dressedView(av.view, game.players);
  const ev = v.event;
  const course = courseOf(v.seed);
  // the knockout's heat on deck, on the hill or just ridden (after the final: the final)
  const cur = ev ? (ev.at ? ev.rounds[ev.at.round]?.heats[ev.at.heat] : ev.rounds.at(-1)?.heats[0]) : undefined;
  const called = cur?.riders.length ? cur.riders : v.order;
  // a lane's bib in the knockout (a rider keeps the one they were called in); the duel's two sides keep their colours
  const bibs = ev ? bibLanes(v.order, called) : null;
  const sides = v.order.map((id, i) => (ev ? teamColor(ev.teamOf[id]) : SIDE_COLORS[i % 2]));
  const stage = useRef<HTMLDivElement>(null);
  const tagEls = useRef<(HTMLSpanElement | null)[]>([]);
  // where the scene has each rider this frame (carried on from the view): the bars and numbers read it, a few times a second
  const shown = useRef(v.race.r);
  const [, setBeat] = useState(0);
  // the panels the scene drew into this frame: their edges are drawn from the same list, in the same frame
  const [drawn, setDrawn] = useState<PackPane[]>([]);
  const drawnKey = useRef('');
  // (a rider called who was not there for a walkover is not stood on the hill)
  const away = v.order.map((id) => !!cur?.lines?.find((l) => l.id === id)?.dns);
  const riderNames = v.order.map(id => nameOf(game, id, 'Rider'));
  const live = useRef({ v, offset, pausedAt: av.pausedAt, sides, away, bibs, riderNames });
  live.current = { v, offset, pausedAt: av.pausedAt, sides, away, bibs, riderNames };
  const beat = useRef(0);
  const { canvasRef: canvas, failed } = useScene3d(
    (cv) => import('../ui/snowcross/scene3d').then(({ createSnowcrossScene }) => createSnowcrossScene(cv)),
    live,
    (scene, at, l) => {
      scene.resize();
      const out = scene.frame(l.v, at, l.sides, l.away, l.bibs ?? undefined, l.riderNames);
      stage.current?.classList.toggle('split', out.split);
      shown.current = out.at;
      // (at once, not at React's next turn: an edge a frame behind the picture would cut across it)
      const key = panesKey(out.panes);
      if (key !== drawnKey.current) { drawnKey.current = key; flushSync(() => setDrawn(out.panes)); }
      // the name tags ride over the riders: moved here, every frame, never through a render
      if (l.bibs && stage.current) {
        const { clientWidth: w, clientHeight: h } = stage.current;
        const boxes = out.tags.map((t, i) => {
          const el = tagEls.current[i];
          if (!el || !t.show) return null;
          const pop = el.querySelector<HTMLElement>('.sx-pop');
          return { x: t.x * w, y: t.y * h, w: Math.max(el.offsetWidth, (pop?.offsetWidth ?? 0) * 1.15),
            h: el.offsetHeight + (pop ? pop.offsetHeight + h * 0.025 : 0) };
        });
        out.tags.forEach((t, i) => {
          const el = tagEls.current[i];
          if (el) el.style.opacity = t.show ? '1' : '0';
        });
        for (const pane of out.panes) {
          const ids = pane.riders.filter(i => boxes[i]).sort((a, b) => a - b);
          packTags(pane, ids.map(i => boxes[i]!), w, h).forEach((box, j) => {
            const el = tagEls.current[ids[j]]!;
            el.style.left = box.x + 'px';
            el.style.top = box.y + 'px';
          });
        }
      }
      if (at - beat.current > 120) { beat.current = at; setBeat((n) => (n + 1) % 1000); }
    },
  );

  useNewEvents([v.race.events], {
    on: tv,
    onEach: (e) => {
      const pitch = LANE_PITCH[e.who] ?? 1;
      if (e.kind === 'pop') { if (e.grade === 'perfect') hear('snowcross.perfect', pitch); else if (e.grade !== 'miss') hear('snowcross.pop', pitch); }
      else if (e.kind === 'takeoff') hear('snowcross.takeoff', pitch);
      else if (e.kind === 'land') hear('snowcross.land', pitch);
      else if (e.kind === 'bump') hear('snowcross.bump');
      else if (e.kind === 'off') hear('snowcross.off', pitch);
      else if (e.kind === 'finish') hear('snowcross.finish', pitch);
    },
  });
  // the gate drops, the race is over; in the knockout also each call to the gate and each heat's result
  useStageSound(`${v.stage}:${ev?.at ? `${ev.at.round}.${ev.at.heat}` : ''}`, tv, (_was, key) => {
    const s = key.split(':')[0];
    if (s === 'racing') hear('game.go'); else if (s === 'done') hear('game.win'); else if (s === 'board') hear('snowcross.board'); else if (s === 'result') hear('snowcross.result');
  });

  const name = (id: string) => nameOf(game, id, 'Someone');
  const riders = v.order.map((_id, i) => (failed ? undefined : shown.current[i]) ?? v.race.r[i]);
  const pct = (s: number) => `${Math.max(0, Math.min(100, (s / course.length) * 100))}%`;
  const count = v.stage === 'gate' ? Math.max(0, Math.ceil((v.stageEndsAt - now) / 1000)) : 0;
  const popOf = (i: number) => {
    const e = [...v.race.events].reverse().find((x) => x.who === i && x.kind === 'pop');
    return e && now - e.at < WORD_MS ? { e, word: POP_WORDS[e.grade || 'miss'] } : null;
  };
  const onHill = v.stage !== 'board';
  const go = v.stage === 'racing' && Math.max(...riders.map((r) => r.s)) < 14;

  // the place on each plate: none in the gate, and riders level with the rider ahead share that rider's place
  const places = platePlaces(riders, v.stage !== 'gate' && v.stage !== 'board');
  // one panel for everyone until the scene says the field has broken up (and whenever it has nothing to say)
  const panes = !failed && drawn.length > 0 && drawn.reduce((sum, pane) => sum + pane.riders.length, 0) === v.order.length ? drawn : drawnPanes([v.order.map((_id, i) => i)], []);

  // ---- the duel: two plates, and the gap between them ----
  const gap = Math.abs(riders[0].s - riders[1].s);
  const plate = (i: 0 | 1) => {
    const id = v.order[i], p = game.players?.[id];
    const pop = popOf(i);
    return (
      <div className={`sx-plate s${i}${leadsAlone(places, i) ? ' lead' : ''}${v.winner === id ? ' won' : ''}`} style={{ ['--team' as string]: SIDE_COLORS[i] }} data-testid={`snowcross-plate-${i}`} data-place={places[i]}>
        <Avatar name={p?.name || id} avatar={p?.avatar} size={44} />
        <span className="sx-plate-name">{name(id)}</span>
        <span className="sx-plate-speed" data-testid={`snowcross-speed-${i}`}>{kmh(riders[i].v)}<small> km/h</small></span>
        {pop && <span key={pop.e.n} className={`sx-pop ${pop.e.grade}`} role="status" data-testid={`snowcross-pop-${i}`}>{pop.word}</span>}
      </div>
    );
  };

  // ---- the knockout: a plate for every rider called, in the lanes they were called to, which never reorder ----
  const lines = ev && (v.stage === 'result' || v.stage === 'done') ? cur?.lines : undefined;
  const eventPlate = (id: PlayerId, lane: number) => {
    const p = game.players?.[id], bib = bibOf(lane), i = v.order.indexOf(id);
    const line = lines?.find((l) => l.id === id);
    // (not at the gate: said on the plate, and no rider of theirs is on the hill)
    const dns = v.stage !== 'board' && (i < 0 || !!cur?.dns?.includes(id) || !!line?.dns);
    const place = dns ? 0 : line ? line.place : v.stage === 'racing' ? places[i] : 0;
    const lead = line ? place === 1 : !dns && i >= 0 && v.stage === 'racing' && leadsAlone(places, i);
    return (
      <div key={id} className={`sxe-plate${dns ? ' dns' : ''}${lead ? ' lead' : ''}`} style={css({ '--bib': bib.hex, '--bib-ink': bib.ink, '--team': teamColor(ev!.teamOf[id]) })}
        data-testid={`snowcross-plate-${lane}`} data-player={id} data-bib={bib.name} data-state={dns ? 'dns' : 'riding'} data-place={place}>
        <i className="sxe-bibno">{lane + 1}</i>
        <Avatar name={p?.name || id} avatar={p?.avatar} size={44} />
        <span className="sxe-plate-who"><span className="sxe-plate-name"><FitName name={name(id)} chars={called.length > 3 ? 10 : called.length > 2 ? 14 : 15} lines={1} /></span><TeamChip game={game} event={ev!} id={id} /></span>
        {dns ? <span className="sxe-plate-dns">Did not start</span> : (
          <>
            <b className="sxe-plate-place" data-testid={`snowcross-place-${lane}`}>{place ? placeWord(place) : ''}</b>
            <span className="sxe-plate-speed f6-num" data-testid={`snowcross-speed-${lane}`}>{kmh(riders[i].v)}<small> km/h</small></span>
          </>
        )}
      </div>
    );
  };

  return (
    <div ref={stage} className={`sx-stage${v.stage === 'done' ? ' over' : ''}${ev ? ' sxe' : ''}`} data-testid="snowcross-stage" data-stage={v.stage} data-seed={v.seed} data-riders={v.order.length} data-form={ev ? 'knockout' : 'duel'}>
      <canvas ref={canvas} className="sx-canvas" aria-label={ev ? 'Riders racing down a snowboard cross course' : 'Two riders racing down a snowboard cross course'} />
      {!ev && <div className="sx-divide" aria-hidden data-testid="snowcross-split" />}
      {/* the knockout, too far apart for one picture: a panel a pack (the scene draws the hill in them) */}
      {ev && onHill && <PackPanes panes={panes} bibs={bibs!} />}
      {/* ... and over each rider their bib and name, wherever they are in the picture */}
      {ev && onHill && !failed && v.order.map((id, i) => {
        const bib = bibOf(bibs![i]), pop = popOf(i);
        return (
          <span key={id || i} ref={(el) => { tagEls.current[i] = el; }} className="sxe-tag" style={css({ '--bib': bib.hex, '--bib-ink': bib.ink, opacity: 0 })} data-testid={`snowcross-tag-${bibs![i]}`} data-player={id}>
            <i>{bibs![i] + 1}</i><FitName name={name(id)} chars={11} lines={1} min={0.6} inline />
            {/* how their press of Jump went: over the rider it belongs to */}
            {pop && <span key={pop.e.n} className={`sx-pop ${pop.e.grade}`} role="status" data-testid={`snowcross-pop-${bibs![i]}`}>{pop.word}</span>}
          </span>
        );
      })}
      {failed && onHill && <p className="sx-nogl" role="status">This screen can't draw the hill in 3D: the race is in the bar below.</p>}
      {!ev && (
        <div className="sx-hud">
          {plate(0)}
          <div className="sx-gap" data-testid="snowcross-gap">
            {v.stage === 'gate' ? <b>In the gate</b> : v.stage === 'done' ? <b>Finish</b> : gap < LEVEL_M ? <b>Level</b> : <><b>{Math.round(gap)} m</b><small>between them</small></>}
          </div>
          {plate(1)}
        </div>
      )}
      {ev && onHill && (
        <div className="sxe-hud" data-n={called.length}>
          <div className="sxe-title">
            <b data-testid="snowcross-heat-title">{ev.at ? heatTitle(ev.roundName, ev.heatNo, ev.heatsInRound) : 'The final'}</b>
            <span data-testid="snowcross-stake">{stakeLine(ev.plan, ev.at ? ev.at.round : ev.plan.rounds.length - 1)}</span>
          </div>
          <div className="sxe-plates" data-testid="snowcross-plates">{called.map((id, lane) => eventPlate(id, lane))}</div>
          {/* (two riders: how far apart, as in the duel) */}
          {v.order.length === 2 && v.stage === 'racing' && (
            <div className="sx-gap sxe-gap" data-testid="snowcross-gap">{gap < LEVEL_M ? <b>Level</b> : <><b>{Math.round(gap)} m</b><small>between them</small></>}</div>
          )}
        </div>
      )}
      {onHill && count > 0 && <div key={count} className="sx-count" role="status" data-testid="snowcross-count">{count}</div>}
      {go && <div className="sx-count go" role="status">Go!</div>}
      {/* the course, start to finish: its jumps, and where each rider is */}
      {onHill && (
        <div className="sx-course" data-testid="snowcross-course">
          <div className="sx-course-line">
            {course.jumps.map((j) => <span key={j.at} className={`sx-mark k${j.size}`} style={{ left: pct(j.at) }} />)}
            <span className="sx-flag" aria-hidden />
            {v.order.map((id, i) => {
              const bib = bibs ? bibOf(bibs[i]) : null;
              return (
                <span key={id || i} className={`sx-runner${bib ? ' sxe-runner' : ''}`} style={css({ left: pct(riders[i].s), '--team': bib ? bib.hex : SIDE_COLORS[i % 2], ...(bib ? { '--bib-ink': bib.ink } : {}) })}
                  data-testid={`snowcross-runner-${i}`} data-s={Math.round(riders[i].s)}>{bib ? bibs![i] + 1 : null}</span>
              );
            })}
          </div>
        </div>
      )}
      {ev && v.stage === 'result' && <Result game={game} event={ev} />}
      {ev && v.stage === 'board' && <Board game={game} v={v} event={ev} now={now} />}
    </div>
  );
}
