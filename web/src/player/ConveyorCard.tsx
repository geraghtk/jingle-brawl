// The Great Gift Conveyor on a phone: your station on your team's belt, close up. Toys roll through
// it with their order on a tag; when one is in your station, tap the piece it asks for before it has
// gone by. A raccoon instead of a toy: shoo it. Small teams work two stations each (one under the
// other). The phone only says which piece: the room decides whether the toy was still there.
import { ArenaWatch } from '../ui/ArenaWatch';
import { nameOf } from '../core/names';
import { posAt } from '../core/minigames/engines/belt';
import { conveyorView } from '../core/minigames/conveyor/view';
import type { ConveyorTeamView, ConveyorView } from '../core/minigames/conveyor/view';
import { useArenaNow } from '../net/hooks';
import { secsLeft } from '../ui/clock';
import { PART_NAMES, TEAM_COLORS, VARIANT_NAMES } from '../ui/conveyor';
import { Belt, Swatch } from '../ui/conveyorBelt';
import { teamOutcome, useOnChange, useSaid, UsThem } from '../ui/arenaPhone';
import { buzz, play } from '../ui/sound';
import { usePlayer } from './PlayerContext';
import '../ui/arena.css';
import '../ui/arenaPhone.css';
import '../ui/conveyor.css';

const NONE = -1;
/** How much belt a phone shows before and after its station (you see a toy coming). */
const LEAD = 0.2, TAIL = 0.05;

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
  if (!mine || !theirs) return <ArenaWatch testid="conveyor-card" title="The Great Gift Conveyor" line="Watch the shared screen: the teams are racing!" />;

  const secs = secsLeft(v.endsAt, now);
  const stations = v.myStations || [];
  const outcome = teamOutcome(v.winner, mine.teamId, 'Level: the host decides.');
  return (
    <div className={`ap cv-card${stations.length > 1 ? ' many' : ''}`} data-testid="conveyor-card" style={{ ['--team' as string]: TEAM_COLORS[mine.teamId] }}>
      <div className="ap-bar">
        <span className="ap-pill" data-testid="conveyor-my-team" title={`Captain: ${name(mine.captainId)}`}>Team {mine.teamId}</span>
        <UsThem className="cv-race" label={`Your team ${mine.delivered} of ${v.quota}, the other team ${theirs.delivered}`} oursTestId="conveyor-ours"
          ours={mine.delivered} theirs={theirs.delivered} oursColor={TEAM_COLORS[mine.teamId]} theirsColor={TEAM_COLORS[theirs.teamId]}>{' '}<small>of {v.quota}</small></UsThem>
        {v.stage !== 'done' && <span className="ap-clock" data-testid="conveyor-clock">{v.stage === 'overtime' ? 'Overtime ' : ''}{secs}s</span>}
      </div>
      {v.stage === 'done' ? (
        <p className={`ap-word cv-wait ${outcome.cls}`} role="status">{outcome.text}</p>
      ) : stations.map((k) => <Station key={k} v={v} team={mine} k={k} now={now} send={send} />)}
    </div>
  );
}

/** One of my stations: the stretch of belt around it, what the toy in it asks for, and the pieces to tap. */
function Station({ v, team, k, now, send }: { v: ConveyorView; team: ConveyorTeamView; k: number; now: number; send: ReturnType<typeof usePlayer>['send'] }) {
  const part = v.parts[k], zone = v.zones[k];
  const [fresh, setSaid] = useSaid<{ text: string; good: boolean }>();
  const here = (p: number) => p >= zone.from && p <= zone.to;
  const riders = team.toys.map((toy) => ({ toy, p: posAt(team, toy.pos, now) }));
  // the one to act on: in my station now; else the next one coming (so its order can be read early)
  const inZone = riders.find((r) => here(r.p));
  const coming = riders.filter((r) => r.p < zone.from).sort((a, b) => b.p - a.p)[0];
  const focus = inZone || coming;
  const done = !!inZone && !inZone.toy.stowaway && (inZone.toy.fitted[k] ?? NONE) !== NONE;
  const fit = async (variant: number) => {
    if (!inZone) return;
    const right = inZone.toy.want[k] === variant;
    buzz(right ? 30 : [60, 40, 60]);
    const ok = await send({ type: 'arena', action: { kind: 'fit', toy: inZone.toy.id, variant } });
    setSaid(ok ? { text: right ? 'On!' : 'Wrong piece: that one is for the bin', good: right } : { text: 'Too late: it has gone by', good: false });
    if (ok) play(right ? 'right' : 'wrong');
  };
  const shoo = async () => {
    if (!inZone) return;
    buzz(50);
    if (await send({ type: 'arena', action: { kind: 'shoo', toy: inZone.toy.id } })) { play('pass'); setSaid({ text: 'Shooed!', good: true }); }
  };
  const raccoon = !!focus?.toy.stowaway;
  return (
    <section className={`cv-station${inZone && !done ? ' live' : ''}`} data-testid={`conveyor-station-${k}`}>
      <header className="cv-station-head">
        <span className="cv-station-name">Your station: {PART_NAMES[part]}</span>
        <span className={`cv-said${fresh?.good ? ' good' : ''}`} aria-live="polite" data-testid={`conveyor-said-${k}`}>{fresh?.text}</span>
      </header>
      <Belt v={v} team={team} now={now} from={zone.from - LEAD} to={zone.to + TAIL} tags mine={[k]} />
      <div className="cv-ask" data-testid={`conveyor-ask-${k}`}>
        {!focus ? 'Waiting for the next toy…'
          : raccoon ? (inZone ? 'A raccoon! Shoo it off the belt!' : 'A raccoon is coming…')
          : done ? 'Fitted. Next one coming…'
          : <>{inZone ? 'It wants' : 'Next one wants'} <Swatch part={part} variant={focus.toy.want[k]} /> <strong>{VARIANT_NAMES[part][focus.toy.want[k]]}</strong></>}
      </div>
      {raccoon ? (
        <button type="button" className="cv-shoo" disabled={!inZone} onPointerDown={(e) => { e.preventDefault(); void shoo(); }} data-testid={`conveyor-shoo-${k}`}>Shoo!</button>
      ) : (
        <div className="cv-choices" role="group" aria-label={`${PART_NAMES[part]} to fit`}>
          {Array.from({ length: v.variants }, (_, variant) => (
            <button key={variant} type="button" className="cv-choice" disabled={!inZone || done} data-testid={`conveyor-fit-${k}-${variant}`}
              aria-label={`${VARIANT_NAMES[part][variant]} ${PART_NAMES[part].toLowerCase()}`}
              onPointerDown={(e) => { e.preventDefault(); void fit(variant); }}>
              <Swatch part={part} variant={variant} big /><span>{VARIANT_NAMES[part][variant]}</span>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
