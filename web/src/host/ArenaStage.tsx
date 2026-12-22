// A runtime mini-game on the TV (core/minigames): the stage of whichever game
// is on (host/stages.ts).
import { useEffect } from 'react';
import { getDef } from '../core/minigames/registry';
import { useServerNow } from '../net/hooks';
import { Briefing, GoFlash, OWN_OPENING, PracticeRibbon, useGo } from '../ui/Briefing';
import { Ceremony } from '../ui/Ceremony';
import { hear } from '../ui/sfx';
import { startCueFor } from '../ui/startSound';
import '../ui/arena.css';
import { useHost } from './HostContext';
import { STAGES } from './stages';
import { Demo } from './Demo';
import { hasDemo } from '../core/minigames/demo/scripts';
import { dressedView } from '../ui/snowcross/fx';
import { RiderShowcase, TeamShowcase } from '../ui/snowcross/Showcase';
import { SIDE_COLORS } from '../ui/teamColors';


export function ArenaStage() {
  const { game, tv } = useHost();
  const now = useServerNow(200);
  const av = game.arenaView;
  const id = av?.gameId;
  const go = useGo(av?.lifecycle, av?.instanceId);
  // the start sound, once, as the instructions give way to the game (ui/startSound.ts)
  useEffect(() => { const cue = go && tv && id ? startCueFor(id) : null; if (cue) hear(cue); }, [go, tv, id]);
  if (!av || !id) return null;
  const Stage = STAGES[id];
  // a game this page doesn't know (the room is newer than the page): say so, never another game's stage
  if (!Stage) return <p className="arena-unknown" role="status" data-testid="arena-unknown">This game needs a newer app. Reload this page.</p>;
  // before it starts: how to play and who is ready, over the game standing still behind it
  const def = getDef(id);
  // the shared screen shows the game being played while the room reads how (host/Demo.tsx): a short scripted match on
  // the game's own engine, slowed and stopped under captions. The real stage waits until the count, so a slow screen
  // draws one game at a time.
  const demo = tv && av.lifecycle === 'briefing' && !av.briefing?.real && !av.briefing?.goAt && hasDemo(id);
  return (
    <>
      {av.lifecycle === 'briefing' && def && (
        <Briefing game={game} av={av} label={def.label} emoji={def.emoji} rules={def.rules} now={now} where="tv"
          extra={demo ? <Demo gameId={id} /> : id === 'north_pole_snowboard_cross' ? (() => {
            const sv = dressedView(av.view, game.players);
            // the knockout shows its two teams, the duel its two riders
            if (sv.event) return <TeamShowcase event={sv.event} game={game} />;
            return <RiderShowcase looks={[sv.looks[0], sv.looks[1]]} colors={SIDE_COLORS} names={[game.players?.[sv.order[0]]?.name || 'Rider', game.players?.[sv.order[1]]?.name || 'Rider']} />;
          })() : undefined} />
      )}
      {go && !OWN_OPENING.has(id) && <GoFlash />}
      {av.practice && av.lifecycle !== 'briefing' && <PracticeRibbon endsAt={av.lifecycle === 'active' ? av.practice.endsAt : undefined} now={now} />}
      <Ceremony game={game} av={av} now={now} where="tv" />
      {/* a new game is a new stage (keyed by the instance): a 3D scene builds its course once, so a replay, or the real
          game after practice, used to be played on the last game's rooftops (Kevin, 2026-11-23) */}
      {!demo && <Stage key={av.instanceId} />}
    </>
  );
}
