// The shared screen (tv.html?room=CODE): open it on whatever is cast to or plugged into the TV.
// It joins with the room code only, so the room sends it the public view: no controls, no
// secrets. The host runs the game from their own phone. Any number of them can watch one room (one in each home
// on a video call); `&big=1` is for one seen through the call: the lobby shows the code to type, large.
import { useState } from 'react';
import { HostProvider } from '../host/HostContext';
import { cleanCode, CODE_LEN } from '../core/roomcode';
import { GameScreen } from '../host/GameScreen';
import { OffsetProvider, useRoom } from '../net/hooks';
import { ConnectionBanner } from '../ui/ConnectionBanner';
import { useWakeLock } from '../ui/wakeLock';
import { bigJoin } from '../net/lan';

const fromUrl = (new URLSearchParams(location.search).get('room') || '').trim().toUpperCase();

export function App() {
  const [room, setRoom] = useState(fromUrl);
  const [typed, setTyped] = useState('');
  if (room) return <Screen room={room} />;
  return (
    <div className="card" style={{ margin: '4rem auto', maxWidth: 420, textAlign: 'center' }} data-testid="tv-room-form">
      <h2>Show a game on this screen</h2>
      <p style={{ color: 'var(--text-secondary)' }}>Enter the room code from the host's phone.</p>
      <input className="input room-code-input" maxLength={CODE_LEN} value={typed} onChange={(e) => setTyped(cleanCode(e.target.value))} placeholder="CODE" />
      <button className="btn btn-primary" style={{ marginTop: '1rem', width: '100%' }} disabled={typed.trim().length !== CODE_LEN}
        onClick={() => { history.replaceState(null, '', `?room=${typed.trim()}${bigJoin(location.search) ? '&big=1' : ''}`); setRoom(typed.trim()); }}>Show it</button>
    </div>
  );
}

function Screen({ room }: { room: string }) {
  const { client, game, offset, fatal, status } = useRoom(room);
  useWakeLock(true);                                   // the room's big screen never dozes off
  if (fatal) return <div className="card" style={{ margin: '4rem auto', maxWidth: 420, textAlign: 'center' }}><p>{fatal}</p><a className="btn btn-primary" href="tv.html">Another room</a></div>;
  const banner = <ConnectionBanner status={status} loaded={!!game} />;
  if (!game) return banner;
  return (
    <OffsetProvider offset={offset}>
      {banner}
      <HostProvider room={room} game={game} client={client} tv><GameScreen onExit={() => {}} /></HostProvider>
    </OffsetProvider>
  );
}
