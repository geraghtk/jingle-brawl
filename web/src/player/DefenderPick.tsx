// Elf Snowball Chaos on the Ready screen: which defender this phone plays as. One is suggested already, so Ready alone will
// do. The choice is kept by the page for as long as it is open, so the real game after a practice round, and the next
// round of a series, start with it too (`useKeptDefender`, on the game's own card).
import { useEffect, useRef } from 'react';
import { DEFENDERS, defenderArt, defenderName } from '../core/minigames/engines/paths';
import type { Shooter } from '../core/minigames/engines/paths';
import { protoView } from '../core/minigames/towerproto/view';
import { arenaPress, useSaid } from '../ui/arenaPhone';
import { usePlayer } from './PlayerContext';
import '../ui/towerproto.css';

let kept: string | null = null;

/** The room has a new game and this phone chose a look earlier: ask for it once (a teammate may have it by now). */
export function useKeptDefender(me: Shooter | undefined, instanceId: string) {
  const { send } = usePlayer();
  const asked = useRef('');
  const want = !!me && !me.chosen && !!kept && me.character !== kept;
  useEffect(() => {
    if (!want || asked.current === instanceId) return;
    asked.current = instanceId;
    void arenaPress(send, { kind: 'character', to: kept });
  }, [want, instanceId, send]);
}

export function DefenderPick() {
  const { game, me, send } = usePlayer();
  const av = game.arenaView!, { field } = protoView(av.view);
  const [said, setSaid] = useSaid();
  const mine = field.shooters.find((s) => s.id === me);
  useKeptDefender(mine, av.instanceId);
  if (!mine) return null;
  return (
    <div className="tp-pick" data-testid="tp-pick">
      <b role="status">{said || 'Choose your defender'}</b>
      <div role="radiogroup" aria-label="Choose your defender">
        {DEFENDERS.map((k) => {
          const taken = field.shooters.some((s) => s.side === mine.side && s.id !== me && s.chosen && s.character === k);
          return (
            <button key={k} type="button" role="radio" aria-checked={mine.character === k} aria-label={taken ? `${defenderName(k)}: taken` : defenderName(k)} disabled={taken} data-testid={`tp-pick-${k}`}
              onClick={() => { void arenaPress(send, { kind: 'character', to: k }, { buzzMs: 15, onRefused: () => setSaid('A teammate just took that one') }).then((ok) => { if (ok) kept = k; }); }}>
              <img src={defenderArt(k, mine.side)} alt="" draggable={false} /><span>{taken ? 'Taken' : defenderName(k)}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
