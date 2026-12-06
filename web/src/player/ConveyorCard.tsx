// The Great Gift Conveyor on a phone: your station's three pieces, and nothing about the toy. What the toy
// is, and the piece it is missing, are on the shared screen only: look up, then find the piece here and tap it
// (three are on offer, each a different kind's) before the toy has gone by. A wrong one makes a creature. A raccoon instead
// of a toy: shoo it. Small teams work two stations each (one under the other). The phone only says which
// piece: the room decides whether the toy was still there. Once the game is decided, the creature parade:
// everyone at the table, playing or watching, votes for the funniest build.
import { useState } from 'react';
import { ArenaWatch } from '../ui/ArenaWatch';
import { nameOf } from '../core/names';
import { posAt } from '../core/minigames/engines/belt';
import { conveyorView } from '../core/minigames/conveyor/view';
import type { ConveyorTeamView, ConveyorView } from '../core/minigames/conveyor/view';
import { useArenaNow } from '../net/hooks';
import { secsLeft } from '../ui/clock';
import { pieceName, stationName, TEAM_COLORS } from '../ui/conveyor';
import { CreatureFigure, PieceIcon } from '../ui/conveyorBelt';
import { teamOutcome, useOnChange, useSaid, UsThem } from '../ui/arenaPhone';
import { buzz, play } from '../ui/sound';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/conveyor.css';

const NONE = -1;

type Send = ReturnType<typeof usePlayer>['send'];

export function ConveyorCard() {
  const { game, send } = usePlayer();
  const v = conveyorView(game.arenaView!.view);
  const name = (id: string) => nameOf(game, id, 'Someone');
  const now = useArenaNow(game.arenaView!, 'frame');     // paused: the belt stands where it was
  const mine = v.teams.find((t) => t.teamId === v.myTeam);
  const theirs = v.teams.find((t) => t.teamId !== v.myTeam);
  // my team's sleigh filled up one more, or lost one to a raccoon
  useOnChange({ delivered: mine?.delivered ?? 0, stolen: mine?.stolen ?? 0 }, (n, was) => {
    if (n.stolen > was.stolen) { play('wrong'); buzz([80, 40, 80]); } else if (n.delivered > was.delivered) play('ding');
  }, [mine?.delivered, mine?.stolen]);
  const parade = v.stage === 'parade' && !!v.parade;
  if (!mine || !theirs) {
    // watching: the parade's vote is open to everyone at the table
    return parade
      ? <div className="ap cv-card" data-testid="conveyor-card"><Parade v={v} now={now} send={send} line={v.winner ? `Team ${v.winner} won the race.` : 'The race ended level.'} /></div>
      : <ArenaWatch testid="conveyor-card" title="The Great Gift Conveyor" line="Watch the shared screen: the teams are racing!" />;
  }

  const secs = secsLeft(v.endsAt, now);
  const stations = v.myStations || [];
  const outcome = teamOutcome(v.winner, mine.teamId, 'Level: the host decides.');
  const running = v.stage === 'running' || v.stage === 'overtime';
  return (
    <div className={`ap cv-card${stations.length > 1 && running ? ' many' : ''}`} data-testid="conveyor-card" style={{ ['--team' as string]: TEAM_COLORS[mine.teamId] }}>
      <div className="ap-bar">
        <span className="ap-pill" data-testid="conveyor-my-team" title={`Captain: ${name(mine.captainId)}`}>Team {mine.teamId}</span>
        <UsThem className="cv-race" label={`Your team ${mine.delivered} of ${v.quota}, the other team ${theirs.delivered}`} oursTestId="conveyor-ours"
          ours={mine.delivered} theirs={theirs.delivered} oursColor={TEAM_COLORS[mine.teamId]} theirsColor={TEAM_COLORS[theirs.teamId]}>{' '}<small>of {v.quota}</small></UsThem>
        {running && <span className="ap-clock" data-testid="conveyor-clock">{v.stage === 'overtime' ? 'Overtime ' : ''}{secs}s</span>}
      </div>
      {parade ? <Parade v={v} now={now} send={send} line={outcome.text} />
        : !running ? <p className={`ap-word cv-wait ${outcome.cls}`} role="status">{outcome.text}</p>
        : stations.map((k) => <Station key={k} v={v} team={mine} k={k} now={now} send={send} />)}
    </div>
  );
}

/** The creature parade: the line-up as big buttons; the one I picked is marked, and I can change my mind until time is up. */
function Parade({ v, now, send, line }: { v: ConveyorView; now: number; send: Send; line: string }) {
  const p = v.parade!;
  const [picked, setPicked] = useState<string | null>(null);   // (shown at once; the room's view confirms it)
  const mineVote = picked ?? p.myVote ?? null;
  const secs = secsLeft(p.endsAt, now);
  const vote = async (id: string) => {
    buzz(25);
    setPicked(id);
    if (await send({ type: 'arena', action: { kind: 'vote', creature: id } })) play('pass');
    else setPicked(null);
  };
  return (
    <section className="cv-parade" data-testid="conveyor-parade">
      <h3>The creature parade!</h3>
      <p className="cv-parade-sub" role="status">{line} Vote for the funniest build: its builders get a Party point. <b data-testid="conveyor-parade-clock">{secs}s</b></p>
      <div className="cv-votes" role="group" aria-label="Vote for the funniest build">
        {p.candidates.map((c) => (
          <button key={c.id} type="button" className={`cv-vote${mineVote === c.id ? ' picked' : ''}`} style={{ ['--team' as string]: TEAM_COLORS[c.teamId] }}
            aria-pressed={mineVote === c.id} data-testid={`conveyor-vote-${c.id}`} onClick={() => void vote(c.id)}>
            <CreatureFigure c={c} />
            <span>{c.name} <small>Team {c.teamId}</small></span>
          </button>
        ))}
      </div>
    </section>
  );
}

/** One of my stations: the stretch of belt around it, what the toy in it is, and the three pieces on offer. */
function Station({ v, team, k, now, send }: { v: ConveyorView; team: ConveyorTeamView; k: number; now: number; send: Send }) {
  const zone = v.zones[k];
  const [fresh, setSaid] = useSaid<{ text: string; good: boolean }>();
  const here = (p: number) => p >= zone.from && p <= zone.to;
  const riders = team.toys.map((toy) => ({ toy, p: posAt(team, toy.pos, now) }));
  // the one to act on: in my station now; else the next one coming (so what it is can be read early)
  const inZone = riders.find((r) => here(r.p));
  const coming = riders.filter((r) => r.p < zone.from).sort((a, b) => b.p - a.p)[0];
  const focus = inZone || coming;
  const done = !!inZone && !inZone.toy.stowaway && (inZone.toy.fitted[k] ?? NONE) !== NONE;
  const fit = async (kind: number) => {
    if (!inZone) return;
    const right = inZone.toy.want[k] === kind;
    buzz(right ? 30 : [60, 40, 60]);
    const ok = await send({ type: 'arena', action: { kind: 'fit', toy: inZone.toy.id, variant: kind } });
    setSaid(ok ? { text: right ? 'On!' : 'Wrong piece: that makes a creature!', good: right } : { text: 'Too late: it has gone by', good: false });
    if (ok) play(right ? 'right' : 'wrong');
  };
  const shoo = async () => {
    if (!inZone) return;
    buzz(50);
    if (await send({ type: 'arena', action: { kind: 'shoo', toy: inZone.toy.id } })) { play('pass'); setSaid({ text: 'Shooed!', good: true }); }
  };
  const raccoon = !!focus?.toy.stowaway;
  // the pieces on offer for the toy in focus (three empty buttons while none is coming, so nothing jumps)
  const choices = focus && !raccoon ? focus.toy.choices[k] || [] : [];
  return (
    <section className={`cv-station${inZone && !done ? ' live' : ''}`} data-testid={`conveyor-station-${k}`}>
      <header className="cv-station-head">
        <span className="cv-station-name">Your station: {stationName(k)}</span>
        <span className={`cv-said${fresh?.good ? ' good' : ''}`} aria-live="polite" data-testid={`conveyor-said-${k}`}>{fresh?.text}</span>
      </header>
      <div className="cv-ask" data-testid={`conveyor-ask-${k}`}>
        {!focus ? 'Waiting for the next toy…'
          : raccoon ? (inZone ? 'A raccoon! Shoo it off the belt!' : 'A raccoon is coming…')
          : done ? 'Fitted. Next one coming…'
          : inZone ? <strong>A toy is here: which piece?</strong>
          : 'One is coming: watch the shared screen'}
      </div>
      {raccoon ? (
        <button type="button" className="cv-shoo" disabled={!inZone} onPointerDown={(e) => { e.preventDefault(); void shoo(); }} data-testid={`conveyor-shoo-${k}`}>Shoo!</button>
      ) : (
        <div className="cv-choices" role="group" aria-label={`Pieces for the ${stationName(k).toLowerCase()}`} data-want={inZone && !done ? pieceName(inZone.toy.want[k], k) : undefined}>
          {Array.from({ length: v.variants }, (_, i) => {
            const kind = choices[i];
            return (
              <button key={i} type="button" className="cv-choice" disabled={!inZone || done || kind == null} data-testid={`conveyor-fit-${k}-${i}`} data-kind={kind == null ? undefined : v.kinds[kind]}
                aria-label={kind == null ? 'No piece yet' : pieceName(kind, k)}
                onPointerDown={(e) => { e.preventDefault(); if (kind != null) void fit(kind); }}>
                {kind == null ? <span aria-hidden /> : <><PieceIcon kind={kind} slot={k} /><span>{pieceName(kind, k)}</span></>}
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
