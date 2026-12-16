// A mini-game full screen on the TV, always, while one is on (the room's big screen is the arena). The console
// shows no game: it says what is on in a card (NowPlaying.tsx), with the host's buttons beside it.
import { useEffect, useState } from 'react';
import { duelAppInfo } from '../core/duelgame';
import { Glyphs } from '../ui/icons';
import '../ui/arena.css';
import { BannerSlot } from './ArenaBanner';
import { ArenaStage } from './ArenaStage';
import { useHost } from './HostContext';

/** Is a mini-game on screen now (running, or its result)? */
export function useArenaOn(): boolean {
  const { game } = useHost();
  return game.currentTurn?.phase === 'minigame_arena' && !!game.arenaView;
}

export function ArenaFull() {
  const { game } = useHost();
  const info = duelAppInfo(game.arenaView?.gameId);
  const [screenFull, setScreenFull] = useState(() => typeof document !== 'undefined' && !!document.fullscreenElement);
  useEffect(() => {
    const on = () => setScreenFull(!!document.fullscreenElement);
    document.addEventListener('fullscreenchange', on);
    return () => document.removeEventListener('fullscreenchange', on);
  }, []);
  const [slot, setSlot] = useState<HTMLDivElement | null>(null);
  const lab = !!game.currentTurn?.lab;
  return (
    <div className="arena-full" data-testid="arena-full">
      <header className="arena-full-head">
        <span className="arena-full-title"><Glyphs>{`${info?.emoji ?? '🎮'} ${info?.label ?? 'Mini-game'}`}</Glyphs>{lab && <small>{game.cup ? ' · Cup round ' + game.cup.round + ' of 3' : ' · practice'}</small>}</span>
        <div ref={setSlot} className="arena-full-banner" />
        <span className="arena-full-tools">
          {!screenFull && document.fullscreenEnabled && (
            <button type="button" className="arena-full-btn" onClick={() => document.documentElement.requestFullscreen?.().catch(() => {})}>⛶ Fill the screen</button>
          )}
        </span>
      </header>
      <div className="arena-full-body"><BannerSlot.Provider value={slot}><ArenaStage /></BannerSlot.Provider></div>
    </div>
  );
}
