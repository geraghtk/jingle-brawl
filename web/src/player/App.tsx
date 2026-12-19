// Phone app: join, then the game screen for this player. Joining returns a session token from the
// room server; a reload goes straight back to the seat with it (no question, unless the address
// names another room: player/resume.ts).
import { dayWords } from '../core/ahead';
import type { InviteView } from '../core/invite';
import { GamePoll } from '../ui/GamePoll';
import { useEffect, useState } from 'react';
import { cleanName, NAME_MAX } from '../core/actions';
import { AVATARS } from '../core/avatars';
import { cleanCode, CODE_LEN } from '../core/roomcode';
import { joinRoom, lobby } from '../net/api';
import { OffsetProvider, useRoom } from '../net/hooks';
import { GameScreen } from './GameScreen';
import { PlayerProvider, useToast } from './PlayerContext';
import { clearSession, loadSession, saveSession } from './session';
import type { Session } from './session';
import { resume } from './resume';
import { ConfirmSheet } from '../ui/ConfirmSheet';
import { Glyphs, Icon } from '../ui/icons';
import { ConnectionBanner } from '../ui/ConnectionBanner';
import { Notice } from '../ui/Notice';
import { SeatTabs } from './SeatTabs';
import { hosts } from '../net/seats';

const params = new URLSearchParams(location.search);

function Hero() {
  return (
    <div className="join-hero">
      {/* the logo's tag says the name: it is the heading, and the name is not written again under it */}
      <h1 className="logo-wrap"><img src="ydlogo3.png" alt="YuleDuel" /></h1>
      <div className="join-tagline">A game of <span>high stakes</span>, <span>low blows</span>, and <span>questionable gifts</span>.</div>
    </div>
  );
}

export function App() {
  const [session, setSession] = useState<Session | null>(null);
  const [saved, setSaved] = useState<Session | null | undefined>(undefined); // undefined = checking
  const [msg, show, toast] = useToast();

  // A saved seat whose room is still there: straight back in. Only a link to ANOTHER room asks.
  useEffect(() => {
    const seat = params.get('seat'), pid = params.get('pid'), room = params.get('room');
    if (seat && pid && room) {
      const s = { room: room.toUpperCase(), playerId: pid, name: params.get('name') || 'Player', token: seat };
      saveSession(s);
      history.replaceState(null, '', location.pathname);   // the link is a key: off the address bar
      setSaved(null);
      setSession(s);
      return;
    }
    const s = loadSession();
    if (!s) { setSaved(null); return; }
    // the room checks the token when the phone connects (a refused one lands on "Join a game");
    // here: is the room still there?
    lobby(s.room).then((l) => {
      const next = resume(s, { room: params.get('room'), rejoin: params.get('rejoin') === '1', roomExists: l.exists });
      if (next === 'forget') { clearSession(); setSaved(null); }
      else if (next === 'ask') setSaved(s);
      else { setSaved(null); setSession(s); }
    })
      .catch(() => setSaved(null));
  }, []);

  // a name already in the lobby: is this the same guest on another device, or somebody else with that name?
  const [ask, setAsk] = useState<null | { room: string; name: string; age: number | null; avatar: string | null }>(null);
  async function join(room: string, rawName: string, age: number | null, avatar: string | null = null, who?: 'again' | 'another') {
    room = room.trim().toUpperCase();
    const name = cleanName(rawName);
    if (room.length !== CODE_LEN) return toast('A room code is six characters. It is on the shared screen.');
    if (!name) return toast('Please enter your name');
    try {
      const out = await joinRoom(room, { name, age, avatar, ...(who === 'again' ? { again: true } : who === 'another' ? { another: true } : {}) });
      if ('taken' in out) { setAsk({ room, name, age, avatar }); return; }
      setAsk(null);
      const { pid, token, waiting } = out;
      const s = { room, playerId: pid, name, token };
      saveSession(s);
      setSession(s);
      if (!waiting) toast('Joined the game! 🎄');
    } catch (e) {
      toast((e as Error).message || 'Could not join. Please try again.');
    }
  }

  return (
    <>
      <div className="container">
        {session ? <Playing session={session} toast={toast} />
          : saved === undefined ? null
          : saved ? <Rejoin s={saved} other={(params.get('room') || '').toUpperCase()} onRejoin={() => setSession(saved)} onOther={() => { clearSession(); setSaved(null); }} />
          : ask ? (
            <div className="card" data-testid="join-taken" style={{ textAlign: 'center', marginTop: '2rem' }}>
              <h2 style={{ marginBottom: '.5rem' }}>Is that you, {ask.name}?</h2>
              <p style={{ color: 'var(--text-secondary)', marginBottom: '1rem' }}>Someone called {ask.name} is already in this game. If that is you on another phone or tablet, the host lets you back in and you keep your seat.</p>
              <div style={{ display: 'grid', gap: '.6rem' }}>
                <button className="btn btn-primary" data-testid="join-again" onClick={() => join(ask.room, ask.name, ask.age, ask.avatar, 'again')}>Yes, that is me</button>
                <button className="btn btn-secondary" data-testid="join-another" onClick={() => join(ask.room, ask.name, ask.age, ask.avatar, 'another')}>No, I am someone else</button>
                <button className="btn btn-secondary" data-testid="join-back" onClick={() => setAsk(null)}>Back</button>
              </div>
            </div>
          ) : <Join onJoin={join} />}
      </div>
      <div className={`toast${show ? ' show' : ''}`} id="toast"><Glyphs>{msg}</Glyphs></div>
    </>
  );
}

function Join({ onJoin }: { onJoin: (room: string, name: string, age: number | null, avatar: string | null) => void }) {
  const [room, setRoom] = useState((params.get('room') || '').toUpperCase());
  const [name, setName] = useState(params.get('name') || '');
  // Only under-16s are asked their age: the youngest duellist picks the duel (V2 Under-16 Exception)
  const [young, setYoung] = useState(false);
  const [age, setAge] = useState('');
  const ageValue = young && age ? Number(age) : null;
  const [avatar, setAvatar] = useState<string | null>(null);
  // avatars already at the table (once the room code is in): one each, so they're greyed out
  const [taken, setTaken] = useState<Set<string>>(new Set());
  // a game made ahead of its party: its invitation (the day, the games on offer and how they are polling)
  const [invite, setInvite] = useState<null | { playOn: number; view: InviteView }>(null);
  useEffect(() => {
    if (room.trim().length !== CODE_LEN) { setTaken(new Set()); setInvite(null); return; }
    let live = true;
    lobby(room.trim()).then((l) => { if (live) setInvite(l.invite && l.playOn ? { playOn: l.playOn, view: l.invite } : null); return l.avatars || []; }).then((list) => {
      if (!live) return;
      const ids = new Set(list);
      setTaken(ids);
      setAvatar((a) => (a && ids.has(a) ? null : a));
    }).catch(() => {});
    return () => { live = false; };
  }, [room]);
  useEffect(() => {
    if (params.get('autoJoin') === '1' && room && name) onJoin(room, name, null, params.get('avatar'));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div id="join-screen" className="join-screen">
      <Hero />
      {invite && (
        <div className="card invite-card" data-testid="invite-card">
          <div className="f6-cap">You are invited</div>
          <h2 className="invite-day">{dayWords(invite.playOn)}</h2>
          <p className="invite-line">A YuleDuel gift exchange{invite.view.apart ? ', played apart on a video call' : ''}. {invite.view.guests === 0 ? 'Be the first one in.' : `${invite.view.guests} ${invite.view.guests === 1 ? 'guest is' : 'guests are'} in so far.`}</p>
          {invite.view.games.length > 0 && <>
            <p className="invite-line"><b>The games on offer.</b> Add your name below to pick the ones you fancy{invite.view.apart ? ' and to enter the gift you are giving' : ''}.</p>
            <GamePoll games={invite.view.games} />
          </>}
        </div>
      )}
      <div className="join-form">
        <input type="text" id="room-code-input" className="room-code-input" placeholder="CODE" maxLength={CODE_LEN} autoComplete="off" autoCapitalize="characters" spellCheck={false}
          value={room} onChange={(e) => setRoom(cleanCode(e.target.value))} />
        <input type="text" id="player-name-input" placeholder="Your name" autoComplete="off" maxLength={NAME_MAX} value={name} onChange={(e) => setName(e.target.value)} />
        <fieldset className="avatar-pick" data-testid="avatar-pick">
          <legend>Pick your avatar <small>{avatar ? AVATARS.find((a) => a.id === avatar)?.label : "or we'll pick one for you"}</small></legend>
          <div className="avatar-grid">
            {AVATARS.map((a) => (
              <button key={a.id} type="button" className={`avatar-opt${avatar === a.id ? ' on' : ''}`} style={{ background: a.color }}
                aria-label={taken.has(a.id) ? `${a.label} (taken)` : a.label} aria-pressed={avatar === a.id} data-avatar={a.id}
                disabled={taken.has(a.id)} onClick={() => setAvatar(avatar === a.id ? null : a.id)}>
                <img src={`art/avatars/${a.id}.webp`} alt="" draggable={false} />
              </button>
            ))}
          </div>
        </fieldset>
        <label className="young-toggle">
          <input type="checkbox" data-testid="under-16" checked={young} onChange={(e) => setYoung(e.target.checked)} />
          <span>I'm under 16 <small>you'll get to pick your duels</small></span>
        </label>
        <p className="young-note" data-testid="under-16-note">Under 16? We keep your age for one rule only: you get to pick your duels.</p>
        {young && (
          <label className="young-age">
            <span>How old are you?</span>
            <select data-testid="age" value={age} onChange={(e) => setAge(e.target.value)}>
              <option value="">Choose</option>
              {Array.from({ length: 11 }, (_, i) => 5 + i).map((a) => <option key={a} value={a}>{a}</option>)}
            </select>
          </label>
        )}
        <button className="btn btn-primary" data-testid="join" disabled={young && !age} onClick={() => onJoin(room, name, ageValue, avatar)}>🎮 Join Game</button>
      </div>
      <p style={{ marginTop: '2rem', color: 'var(--text-muted)', fontSize: '0.85rem' }}>Ask the host for the room code, or <a href="host.html" data-testid="host-a-game">host a new game</a>. <a href="/" data-testid="home-link">YuleDuel home</a></p>
      <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>No accounts, nothing kept after the party. <a href="rules.html" target="_blank" rel="noreferrer" data-testid="rules-link">Rules</a> · <a href="privacy.html" target="_blank" rel="noreferrer" data-testid="privacy-link">Privacy</a> · <a href="terms.html" target="_blank" rel="noreferrer" data-testid="terms-link">Terms</a></p>
      <Notice />
    </div>
  );
}

/** Only when this phone has a seat in one room and the link it opened names another: which one? */
function Rejoin({ s, other, onRejoin, onOther }: { s: Session; other: string; onRejoin: () => void; onOther: () => void }) {
  return (
    <div id="join-screen" className="join-screen">
      <Hero />
      <div className="card" data-testid="rejoin-choice" style={{ marginTop: 0, maxWidth: 320, textAlign: 'center' }}>
        <h3 style={{ marginBottom: '0.5rem', overflowWrap: 'anywhere' }}>{s.name}, you have a seat in room {s.room}</h3>
        <p style={{ color: 'var(--text-secondary)', marginBottom: '1rem' }}>
          This link is for room <strong style={{ color: 'var(--accent-gold)' }}>{other}</strong>. Which game?
        </p>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
          <button className="btn btn-primary" id="rejoin-btn" data-testid="rejoin" onClick={onRejoin}><Icon name="swap" /> Back to room {s.room}</button>
          <button className="btn btn-secondary" data-testid="join-other" onClick={onOther}>Join room {other}</button>
        </div>
      </div>
    </div>
  );
}

/** This phone's own view of the room, live. A refused token means the phone isn't in that game
 *  any more: back to the join screen. */
function Playing({ session, toast }: { session: Session; toast: (m: string) => void }) {
  const { client, game, offset, fatal, status } = useRoom(session.room, session.token);
  const [leaving, setLeaving] = useState(false);
  // no seat and no place at the door: the host turned this phone away (or took its seat)
  const out = !!game && !game.players?.[session.playerId] && !game.knocks?.[session.playerId];
  useEffect(() => { if (fatal || out) clearSession(); }, [fatal, out]);
  if (fatal) {
    return <div className="card" style={{ margin: '2rem auto', maxWidth: 320, textAlign: 'center' }}><p>{fatal}</p><button className="btn btn-primary" onClick={() => location.reload()}>Join a game</button></div>;
  }
  const banner = <ConnectionBanner status={status} loaded={!!game} />;
  if (!game) return banner;
  if (out) {
    return (
      <div className="card door-card" data-testid="door-out">
        <h2>Not this time</h2>
        <p>The host did not let this phone in, or took it out of the game. If that was a mistake, ask them and join again.</p>
        <button className="btn btn-primary" onClick={() => { client.stop(); location.reload(); }}>Back to the start</button>
      </div>
    );
  }
  if (!game.players?.[session.playerId]) {
    return (
      <>
        {banner}
        <div className="card door-card" data-testid="door-waiting" role="status">
          <h2>Waiting for the host</h2>
          <p>{game.phase === 'lobby' ? 'The host is letting people in one by one.' : 'The game has started, so the host has to let you in.'} Tell them <b>{session.name}</b> is at the door.</p>
          <button className="btn btn-secondary" onClick={() => { client.stop(); clearSession(); location.reload(); }}>Never mind</button>
        </div>
      </>
    );
  }
  const leave = () => {
    client.stop();
    clearSession();
    location.reload();
  };
  const onLeave = () => setLeaving(true);
  return (
    <OffsetProvider offset={offset}>
      {banner}
      <PlayerProvider room={session.room} me={session.playerId} game={game} toast={toast} client={client}>
        {hosts(session.room) ? <SeatTabs><GameScreen onLeave={onLeave} /></SeatTabs> : <GameScreen onLeave={onLeave} />}
        {leaving && (
          <ConfirmSheet testid="leave-sheet" title="Leave this game?" danger confirm="Leave game" cancel="Stay in the game"
            body="This phone gives up its seat. Your chips and gift stay at the table, and the host can give you a link back in."
            onConfirm={leave} onClose={() => setLeaving(false)} />
        )}
      </PlayerProvider>
    </OffsetProvider>
  );
}
