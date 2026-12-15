import type { Game } from '../core/types';
import type { RoomClient } from '../net/client';
import { HostProvider } from '../host/HostContext';
import { GameScreen } from '../host/GameScreen';
import '../ui/chips';
import '../host/host.css';

export default function Stage(props: { room: string; game: Game; client: RoomClient }) {
  return <HostProvider {...props} tv><GameScreen onExit={() => {}} /></HostProvider>;
}
