import { CupBoard } from './CupBoard';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { cleanCode, CODE_LEN, isCode } from '../core/roomcode';
import { labGames, practiceSeats } from '../core/minigames/lab';
import type { PartyGame } from '../core/party';
import { createPractice, pairPractice } from '../net/api';
import { useJoinOrigin } from '../net/lan';
import { OffsetProvider, useRoom } from '../net/hooks';
import { ConnectionBanner } from '../ui/ConnectionBanner';
import { ErrorBoundary } from '../ui/ErrorBoundary';
import { useQrSvg } from '../ui/qr';
import { useWakeLock } from '../ui/wakeLock';
import '../ui/frost.css';
import './practice.css';

const Stage = lazy(() => import('./Stage'));
const Controls = lazy(() => import('./Controls'));
const games = labGames();
const knockout = 'nutcracker_knockout';
const params = new URLSearchParams(location.search);
const hostingCup = params.has('cup');
const seatKey = (code: string) => 'jb_practice_seat_' + code;
type Seat = { pid: string; token: string };

function Entry() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  async function create() {
    setBusy(true);
    try {
      const { code } = await createPractice(hostingCup);
      location.assign((hostingCup ? '?cup&screen=' : '?screen=') + code);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  }
  if (hostingCup) return <main className="practice-card"><a className="home-link" href="/" data-testid="home-link"><img src="/ydmark.png" alt="" width="22" height="22" />YuleDuel home</a><img className="duel-art" src="/art/icons/minicup.webp" alt="" />
    <h1>Host a cup</h1><p>A few rounds of mini-games for two to eight players, with a cup at the end. Open this page on a shared screen, then scan its code with each player’s phone. The first phone chooses the games.</p>
    <button className="btn btn-primary" disabled={busy} onClick={create}>This is the shared screen</button>
    <a href="?cup&controller">Join from my phone</a><p role="alert">{error}</p></main>;
  return <main className="practice-card"><a className="home-link" href="/" data-testid="home-link"><img src="/ydmark.png" alt="" width="22" height="22" />YuleDuel home</a><img className="duel-art" src="/site/game-knockout.webp" alt="" />
    <h1>Try a Duel</h1><p>A practice duel against bots, no party needed. You need two screens: one to watch, and your phone to play on.</p>
    <ol className="practice-steps">
      <li><b>Start on the shared screen.</b> Open {location.host}/duel.html on a laptop, a monitor, or a TV on an HDMI cable. Casting shows the picture with a delay. <a href="/play-anywhere.html#room">Which screens work</a></li>
      <li><b>Press “This is the shared screen”.</b> A code comes up.</li>
      <li><b>Scan the code with your phone.</b> Your phone becomes the controller.</li>
      <li><b>Pick a game and press Start.</b> Watch the shared screen, play on your phone.</li>
    </ol>
    <button className="btn btn-primary" disabled={busy} onClick={create}>This is the shared screen</button>
    <a className="btn btn-secondary" href="?controller">This is my phone</a>
    <p className="practice-note">On your phone already? Do step 1 on the other screen first.</p><p role="alert">{error}</p></main>;
}

function Shared({ code }: { code: string }) {
  const { game, status, fatal, client, offset } = useRoom(code);
  useWakeLock(true);
  const origin = useJoinOrigin();
  const address = origin();
  const url = address + '/duel.html?' + (game?.cup ? 'cup&' : '') + 'controller=' + code;
  const qr = useQrSvg(url, { margin: 16 });
  if (fatal) return <Recovery />;
  if (!game) return <ConnectionBanner status={status} loaded={false} />;
  if (game.cup && game.cup.phase !== 'playing') return <CupBoard game={game} client={client} pairing={<>
    <p>Scan with each phone or enter this code in the homepage Join box.</p>
    <a className="practice-qr" href={url} aria-label="Join the cup" dangerouslySetInnerHTML={{ __html: qr }} /><strong className="practice-code">{code}</strong>
  </>} />;
  const player = Object.values(game.players || {}).find(p => !p.isBot);
  if (game.currentTurn?.lab) return <OffsetProvider offset={offset}><ConnectionBanner status={status} loaded /><Suspense fallback={<p>Opening the shared screen…</p>}><Stage room={code} game={game} client={client} /></Suspense></OffsetProvider>;
  return <main className="practice-card">
    {player ? <><h1>{player.connected === false ? 'Controller disconnected' : 'Controller connected'}</h1><p>Choose a game and press Start on your phone.</p></> :
    <><h1>Pair your controller</h1><p>Keep this screen open. Scan the code with your phone to use it as your controller.</p>
    <a className="practice-qr" href={url} aria-label="Open the controller" dangerouslySetInnerHTML={{ __html: qr }} />
    <strong className="practice-code">{code}</strong><p>On your phone, open <b>{new URL(address).host}/duel.html</b>, choose “This is my phone” and enter this code.</p></>}
    <ConnectionBanner status={status} loaded /></main>;
}

function Recovery() {
  return <main className="practice-card"><h1>Practice session ended</h1><p>Open Try a Duel on the shared screen for a fresh code.</p>
    <a className="btn btn-primary" href="/duel.html">Start over</a><a href="?controller">Enter another code</a></main>;
}

function Controller() {
  const initial = (params.get('controller') || '').toUpperCase();
  const [name, setName] = useState('');
  const [code, setCode] = useState(initial);
  const [seat, setSeat] = useState<Seat | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const started = useRef(false);
  async function pair(value: string) {
    setBusy(true); setError('');
    try {
      const saved = localStorage.getItem(seatKey(value));
      const paired: Seat = saved ? JSON.parse(saved) : await pairPractice(value, name);
      localStorage.setItem(seatKey(value), JSON.stringify(paired));
      history.replaceState(null, '', (hostingCup ? '?cup&controller=' : '?controller=') + value);
      setCode(value); setSeat(paired);
    } catch (e) { setError((e as Error).message + ' Check the shared screen, or open Try a Duel there for a fresh code.'); }
    finally { setBusy(false); }
  }
  useEffect(() => {
    if (!started.current && isCode(initial) && (!hostingCup || localStorage.getItem(seatKey(initial)))) { started.current = true; void pair(initial); }
  }, [initial]);
  if (seat) return <Match code={code} seat={seat} />;
  return <main className="practice-card"><a className="home-link" href="/" data-testid="home-link"><img src="/ydmark.png" alt="" width="22" height="22" />YuleDuel home</a><h1>{hostingCup ? 'Join the cup' : 'Connect your controller'}</h1>
    {hostingCup ? <p>Use the code on the shared screen.</p> : <p>Open {location.host}/duel.html on the screen you will watch and press “This is the shared screen”. Then scan its code, or type the six characters here.</p>}
    <form onSubmit={e => { e.preventDefault(); if (!busy && isCode(code)) void pair(code); }}>
      {hostingCup && <label>Your name<input value={name} maxLength={24} onChange={e => setName(e.target.value)} /></label>}
      <label htmlFor="practice-code">{hostingCup ? 'Cup code' : 'Practice code'}</label><input id="practice-code" className="input" autoCapitalize="characters" autoComplete="off" spellCheck={false} maxLength={CODE_LEN} value={code} onChange={e => setCode(cleanCode(e.target.value))} />
      <button className="btn btn-primary" disabled={busy || !isCode(code)}>Pair controller</button>
    </form><p role="alert">{error}</p><a href="/duel.html">Choose a different screen</a></main>;
}

function Match({ code, seat }: { code: string; seat: Seat }) {
  const { game, offset, client, status, fatal } = useRoom(code, seat.token);
  const [pick, setPick] = useState(false);
  const [selected, setSelected] = useState(knockout);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  if (fatal) return <Recovery />;
  if (!game) return <ConnectionBanner status={status} loaded={false} />;
  const lab = game.currentTurn?.lab;
  const over = game.arenaView?.lifecycle === 'completed' || game.arenaView?.lifecycle === 'cancelled' || (game.minigame as PartyGame | undefined)?.phase === 'results';
  async function start(gameId: string) {
    setBusy(true); setError('');
    const ack = await client.send({ type: 'practice_start', gameId });
    if (ack.ok) setPick(false); else setError(ack.error || 'Please try again.');
    setBusy(false);
  }
  const info = games.find(g => g.id === selected)!;
  const banner = <ConnectionBanner status={status} loaded />;
  if (game.cup && game.cup.phase !== 'playing') return <CupBoard game={game} client={client} me={seat.pid} />;
  if (lab && (!over || game.cup)) return <OffsetProvider offset={offset}>{banner}<Suspense fallback={<p>Getting your controls ready…</p>}>
    <Controls room={code} me={seat.pid} game={game} client={client} /></Suspense></OffsetProvider>;
  return <main className="practice-card">{banner}<h1>{over ? 'Duel complete' : 'Controller connected'}</h1>
    {over && !pick ? <><p>See the result on the shared screen.</p><button className="btn btn-primary" disabled={busy} onClick={() => start(lab!.gameId)}>Rematch</button></> :
    <>{pick && <><label htmlFor="practice-game">Choose a game</label><select id="practice-game" value={selected} onChange={e => setSelected(e.target.value)}>{games.map(g => <option key={g.id} value={g.id}>{g.label}</option>)}</select>
    <p>AI Art Critic needs a hosted gift exchange with two duelists and a configured critic. <a href="/rules.html#game-drawoff">Game rules</a></p></>}
    <h2>{info.label}</h2><p>{selected === knockout ? 'Tap Jab for a quick punch. Haymaker breaks a block. Hold Block or tap Dodge to defend.' : info.rules}</p>
    <small>Your phone + shared screen · {practiceSeats(selected) - 1} {practiceSeats(selected) === 2 ? 'bot' : 'bots'}</small>
    <button className="btn btn-primary" disabled={busy} onClick={() => start(selected)}>Start {info.label}</button></>}
    {!pick && <button className="btn btn-secondary" onClick={() => setPick(true)}>Try another game</button>}
    {over && <button className="btn btn-secondary" disabled={busy} onClick={async () => {
      setBusy(true); const ack = await client.send({ type: 'cup_open' });
      if (!ack.ok) setError(ack.error || 'Please try again.');
      setBusy(false);
    }}>Start a cup with this phone</button>}
    {over && <a href="/host.html">Host a gift exchange</a>}<p role="alert">{error}</p></main>;
}

const screen = params.get('screen');
createRoot(document.getElementById('root')!).render(<ErrorBoundary where={screen ? 'tv' : 'phone'}>{screen ? <Shared code={screen} /> : params.has('controller') ? <Controller /> : <Entry />}</ErrorBoundary>);
