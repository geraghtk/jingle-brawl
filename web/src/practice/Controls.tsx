import type { Game } from '../core/types';
import type { RoomClient } from '../net/client';
import { GameScreen } from '../player/GameScreen';
import { PlayerProvider, useToast } from '../player/PlayerContext';
import '../ui/chips';
import '../player/player.css';

export default function Controls(props: { room: string; me: string; game: Game; client: RoomClient }) {
  const [message, show, toast] = useToast();
  return <PlayerProvider {...props} toast={toast}><GameScreen onLeave={() => location.assign('/duel.html')} />
    {show && <div className="toast" role="status">{message}</div>}</PlayerProvider>;
}
