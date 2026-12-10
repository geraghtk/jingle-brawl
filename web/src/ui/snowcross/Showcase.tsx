// Before a North Pole Snowboard Cross race, on the shared screen: the riders as they are being dressed on their
// phones, each turning on a disc of snow over their name. The duel shows its two riders "vs" (the same 3D preview
// the phone's wardrobe shows); the team knockout shows the two teams, every rider in their look, captains first.
import { useEffect, useRef } from 'react';
import type { CSSProperties } from 'react';
import { nameOf } from '../../core/names';
import type { RiderLook, SnowcrossEventView } from '../../core/minigames/snowcross/view';
import type { Game } from '../../core/types';
import { FitName } from '../FittedName';
import { teamColor } from '../teamColors';
import { teamTitle } from './eventwords';
import { KIND_NAMES, lineupGrid } from './fx';
import type { RiderLineup } from './lineup3d';
import type { RiderPreview } from './preview3d';
import './snowcross.css';
import './eventstage.css';

function Turning({ look, team, name }: { look: RiderLook; team: string; name: string }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const preview = useRef<RiderPreview | null>(null);
  const shown = useRef({ look, team });
  shown.current = { look, team };
  useEffect(() => {
    let gone = false;
    import('./preview3d').then(({ createRiderPreview }) => {
      if (gone || !canvas.current) return;
      preview.current = createRiderPreview(canvas.current);
      preview.current.set(shown.current.look, shown.current.team);
    }).catch(() => { /* no 3D on this screen: the names still stand */ });
    return () => { gone = true; preview.current?.dispose(); preview.current = null; };
  }, []);
  useEffect(() => { preview.current?.set(look, team); }, [look.kind, look.jacket, look.board, look.hat, look.scarf, look.goggles, team]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <figure className="sx-show-one" style={{ ['--team' as string]: team }}>
      <canvas ref={canvas} className="sx-show-canvas" aria-hidden />
      <figcaption><b>{name}</b><span>{KIND_NAMES[look.kind]}</span></figcaption>
    </figure>
  );
}

export function RiderShowcase({ looks, names, colors }: { looks: [RiderLook, RiderLook]; names: [string, string]; colors: [string, string] }) {
  return (
    <div className="sx-show" data-testid="snowcross-showcase">
      <Turning look={looks[0]} team={colors[0]} name={names[0]} />
      <span className="sx-show-vs" aria-hidden>vs</span>
      <Turning look={looks[1]} team={colors[1]} name={names[1]} />
    </div>
  );
}

const lookId = (l: RiderLook) => `${l.kind}|${l.jacket}|${l.board}|${l.hat}|${l.scarf}|${l.goggles}`;

/** The knockout's two teams: up to eight riders a side (two rows above four), the captain first. */
export function TeamShowcase({ event, game }: { event: SnowcrossEventView; game: Game }) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const lineup = useRef<RiderLineup | null>(null);
  const teams = event.teams.map((t) => ({ ...t, ids: [t.captainId, ...t.memberIds.filter((id) => id !== t.captainId)].filter((id) => t.memberIds.includes(id)) }));
  // every rider in the order of their windows on the page
  const riders = teams.flatMap((t) => t.ids.map((id) => ({ look: event.allLooks[id], team: teamColor(t.teamId) })));
  const shown = useRef(riders);
  shown.current = riders;
  useEffect(() => {
    let gone = false;
    import('./lineup3d').then(({ createRiderLineup }) => {
      if (gone || !canvas.current || !box.current) return;
      const root = box.current;
      lineup.current = createRiderLineup(canvas.current, () => root.querySelectorAll('[data-sx-window]'));
      lineup.current.set(shown.current);
    }).catch(() => { /* no 3D on this screen: the names still stand */ });
    return () => { gone = true; lineup.current?.dispose(); lineup.current = null; };
  }, []);
  const key = teams.map((t) => t.ids.map((id) => `${id}:${lookId(event.allLooks[id])}`).join(',')).join('/');
  useEffect(() => { lineup.current?.set(shown.current); }, [key]);
  return (
    <div ref={box} className="sxl" data-testid="snowcross-showcase" data-form="teams">
      <canvas ref={canvas} className="sxl-canvas" aria-hidden />
      {teams.map((t) => {
        const grid = lineupGrid(t.ids.length);
        return (
          <section key={t.teamId} className="sxl-team" style={{ ['--team' as string]: teamColor(t.teamId) } as CSSProperties} data-testid={`snowcross-showcase-team-${t.teamId}`} data-riders={t.ids.length}>
            <header className="sxl-head"><i aria-hidden /><FitName name={teamTitle(nameOf(game, t.captainId, 'Rider'))} chars={22} lines={1} inline /><small>{t.ids.length} {t.ids.length === 1 ? 'rider' : 'riders'}</small></header>
            <div className="sxl-grid" style={{ gridTemplateColumns: `repeat(${grid.cols}, minmax(0, 1fr))` }} data-rows={grid.rows} data-cols={grid.cols}>
              {t.ids.map((id) => (
                <figure key={id} className={`sxl-one${id === t.captainId ? ' captain' : ''}`} data-testid={`snowcross-showcase-rider-${id}`}>
                  <span className="sxl-slot" data-sx-window="" />
                  <figcaption><FitName name={nameOf(game, id, 'Rider')} chars={grid.cols >= 4 ? 12 : grid.cols === 3 ? 16 : 22} lines={1} min={0.5} /></figcaption>
                </figure>
              ))}
            </div>
          </section>
        );
      })}
    </div>
  );
}
