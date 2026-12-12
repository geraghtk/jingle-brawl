// The Great Gift Conveyor on a phone: your station's three pieces, and nothing about the toy. What the toy
// is, and the piece it is missing, are on the shared screen only: look up, then find the piece here and tap it
// (three are on offer, each a different kind's) before the toy has gone by. A wrong one makes a creature. A raccoon instead
// of a toy: shoo it. Small teams work two stations each (one under the other). The phone only says which
// piece: the room decides whether the toy was still there. Once the game is decided, the creature parade:
// each creature in turn, as on the shared screen. No round clock (only overtime's, or the long stop's last seconds).
import { ArenaWatch } from '../ui/ArenaWatch';
import { nameOf } from '../core/names';
import { posAt } from '../core/minigames/engines/belt';
import { conveyorView, paradeTurn } from '../core/minigames/conveyor/view';
import type { ConveyorTeamView, ConveyorView } from '../core/minigames/conveyor/view';
import { useArenaNow } from '../net/hooks';
import { secsLeft } from '../ui/clock';
import { pieceName, stationName, TEAM_COLORS } from '../ui/conveyor';
import { CreatureFigure, PieceIcon } from '../ui/conveyorBelt';
import { buildersOf } from '../ui/conveyorFactory';
import { teamOutcome, useOnChange, useSaid, UsThem } from '../ui/arenaPhone';
import { buzz } from '../ui/sound';
import { hear } from '../ui/sfx';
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
    if (n.stolen > was.stolen) { hear('conveyor.stolen'); buzz([80, 40, 80]); } else if (n.delivered > was.delivered) hear('conveyor.delivered');
  }, [mine?.delivered, mine?.stolen]);
  const parade = v.stage === 'parade' && !!v.parade;
  if (!mine || !theirs) {
    // watching: the parade is for everyone at the table
    return parade
      ? <div className="ap cv-card" data-testid="conveyor-card"><Parade v={v} now={now} name={name} line={v.winner ? `Team ${v.winner} won the race.` : 'The race ended level.'} /></div>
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
        {running && (v.stage === 'overtime' || secs <= 20) && <span className="ap-clock" data-testid="conveyor-clock">{v.stage === 'overtime' ? 'Overtime ' : 'Last toys '}{secs}s</span>}
      </div>
      {parade ? <Parade v={v} now={now} name={name} line={outcome.text} />
        : !running ? <p className={`ap-word cv-wait ${outcome.cls}`} role="status">{outcome.text}</p>
        : stations.map((k) => <Station key={k} v={v} team={mine} k={k} now={now} send={send} />)}
    </div>
  );
}

/** The creature parade: the creature that has the floor on the shared screen, its name and who built it. Nothing to press. */
function Parade({ v, now, line, name }: { v: ConveyorView; now: number; line: string; name: (id: string) => string }) {
  const p = v.parade!;
  const c = p.candidates[paradeTurn(p, now)];
  return (
    <section className="cv-parade" data-testid="conveyor-parade">
      <h3>The creature parade!</h3>
      <p className="cv-parade-sub" role="status">{line} Look what came off the line.</p>
      {c && (
        <div key={c.id} className="cv-show mo-pop" style={{ ['--team' as string]: TEAM_COLORS[c.teamId] }} data-testid="conveyor-shown">
          <CreatureFigure c={c} />
          <b>{c.name}</b>
          <small>Team {c.teamId} · built by {buildersOf(c).map(name).join(', ')}</small>
        </div>
      )}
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
    if (ok) hear(right ? 'conveyor.fitRight' : 'conveyor.fitWrong');
  };
  const shoo = async () => {
    if (!inZone) return;
    buzz(50);
    if (await send({ type: 'arena', action: { kind: 'shoo', toy: inZone.toy.id } })) { hear('conveyor.shoo'); setSaid({ text: 'Shooed!', good: true }); }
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
