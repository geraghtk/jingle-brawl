// The unwrap check (a dev page: npm run dev, then /unwrap-check.html): a gift read from a shop's link, then
// unwrapped as the shared screen and a phone show it, without playing a night to that point. It uses the real
// thing at each step: a throwaway room on this dev server (so the room server's own link reader is asked, with a
// real seat's token), the phone's own picture shrinking, and the game's own unwrap scene (ui/Unwrap.tsx). The
// scene runs on this page's clock (there is no turn behind it). ?url=... reads a link as the page opens.
import { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import '../ui/frost.css';
import '../host/host.css';
import '../ui/tvstage.css';
import { clipWords, PLEDGE_ABOUT_MAX, PLEDGE_NAME_MAX, UNWRAP_MS, UNWRAP_REVEAL_MS } from '../core/pledge';
import type { Game, Turn } from '../core/types';
import { createRoom, joinRoom, readGiftLink } from '../net/api';
import { pictureBlob, shrinkPhoto } from '../player/PledgeCard';
import { Unwrap } from '../ui/Unwrap';
import './unwrapcheck.css';

interface Gift { name: string; about: string; photo?: string }
type Seat = { room: string; token: string } | { error: string } | null;
type Read = { s: 'idle' } | { s: 'busy' } | { s: 'read'; ms: number; raw: { name: string; about?: string; picture: string } } | { s: 'no'; why: string };

const kb = (dataUrl: string | undefined) => (dataUrl ? `${Math.round(dataUrl.length * 0.75 / 1024)} KB` : 'none');

function Check() {
  const [seat, setSeat] = useState<Seat>(null);
  const [url, setUrl] = useState(() => new URLSearchParams(location.search).get('url') || '');
  const [read, setRead] = useState<Read>({ s: 'idle' });
  const [gift, setGift] = useState<Gift>({ name: '', about: '' });
  const [opener, setOpener] = useState('Kevin');
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const file = useRef<HTMLInputElement>(null);

  // a throwaway room on a video-call night, and one seat in its lobby: what the link reader asks for
  useEffect(() => {
    let on = true;
    (async () => {
      try {
        const made = await createRoom({ giftsAhead: true });
        const me = await joinRoom(made.code, { name: 'Unwrap check', another: true });
        if (on && 'token' in me) setSeat({ room: made.code, token: me.token });
      } catch (e) { if (on) setSeat({ error: (e as Error).message || 'no room server' }); }
    })();
    return () => { on = false; };
  }, []);

  useEffect(() => {
    if (startedAt == null) return;
    const t = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(t);
  }, [startedAt]);

  const go = async (link = url) => {
    if (!seat || 'error' in seat || !link.trim()) return;
    setRead({ s: 'busy' });
    setStartedAt(null);
    const t0 = performance.now();
    try {
      const r = await readGiftLink(seat.room, seat.token, link.trim());
      if (!r.ok) { setRead({ s: 'no', why: r.error }); return; }
      const blob = pictureBlob(r.image);
      const photo = blob ? (await shrinkPhoto(blob)) ?? undefined : undefined;
      setGift({ name: clipWords(r.name, PLEDGE_NAME_MAX), about: clipWords(r.about || '', PLEDGE_ABOUT_MAX), ...(photo ? { photo } : {}) });
      setRead({ s: 'read', ms: Math.round(performance.now() - t0), raw: { name: r.name, about: r.about, picture: r.image ? `${r.image.slice(5, r.image.indexOf(';'))}, ${kb(r.image)}` : 'none' } });
    } catch (e) { setRead({ s: 'no', why: (e as Error).message || 'That did not go through' }); }
  };
  // ?url=... : read it as soon as the seat is there
  const asked = useRef(false);
  useEffect(() => {
    if (asked.current || !seat || 'error' in seat || !url.trim()) return;
    asked.current = true;
    void go(url);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seat]);

  const game = { phase: 'main', players: { p1: { name: opener.trim() || 'Someone', chips: 10 } } } as unknown as Game;
  const turn: Turn | null = startedAt == null ? null
    : { phase: 'unwrapping', openerId: 'p1', activePlayerId: 'p1', unwrapAt: startedAt, unwrap: { name: gift.name.trim() || 'A gift', ...(gift.about.trim() ? { about: gift.about.trim() } : {}), ...(gift.photo ? { photo: gift.photo } : {}) } };
  const elapsed = startedAt == null ? 0 : now - startedAt;

  return (
    <div className="uc">
      <header className="uc-head">
        <h1 className="f6-disp">Unwrap check</h1>
        <p>Paste a product's link, see what the room server reads from it, then unwrap it. A dev page: nothing here is part of a game.</p>
      </header>

      <section className="uc-card">
        <h2 className="f6-disp">1. The gift</h2>
        <div className="uc-row">
          <input className="input" type="url" placeholder="Paste a product's link" aria-label="A product's link" data-testid="uc-url" value={url}
            onChange={(e) => setUrl(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') void go(); }} />
          <button type="button" className="btn btn-primary" data-testid="uc-read" disabled={!seat || 'error' in seat || !url.trim() || read.s === 'busy'} onClick={() => void go()}>{read.s === 'busy' ? 'Reading…' : 'Read the link'}</button>
        </div>
        {seat && 'error' in seat && <p className="uc-bad" role="alert">No room server to ask ({seat.error}). Start it with npm run dev.</p>}
        {!seat && <p className="uc-note">Making a room to ask from…</p>}
        {read.s === 'no' && <p className="uc-bad" role="alert" data-testid="uc-error">{read.why}. You can still type the gift below and unwrap that.</p>}
        {read.s === 'read' && (
          <dl className="uc-raw" data-testid="uc-raw">
            <div><dt>The page's title</dt><dd>{read.raw.name}</dd></div>
            <div><dt>Its description</dt><dd>{read.raw.about || <em>none</em>}</dd></div>
            <div><dt>Its picture</dt><dd>{read.raw.picture}; kept as a {kb(gift.photo)} JPEG</dd></div>
            <div><dt>Took</dt><dd>{read.ms} ms</dd></div>
          </dl>
        )}
        <div className="uc-gift">
          {gift.photo ? <img className="uc-pic" src={gift.photo} alt="The gift's picture" data-testid="uc-photo" /> : <span className="uc-pic none" aria-hidden>🎁</span>}
          <div className="uc-fields">
            <label>Name (as the game keeps it: {PLEDGE_NAME_MAX} characters)
              <input className="input" type="text" maxLength={PLEDGE_NAME_MAX} data-testid="uc-name" value={gift.name} onChange={(e) => setGift({ ...gift, name: e.target.value })} />
            </label>
            <label>A line about it ({PLEDGE_ABOUT_MAX} characters)
              <input className="input" type="text" maxLength={PLEDGE_ABOUT_MAX} data-testid="uc-about" value={gift.about} onChange={(e) => setGift({ ...gift, about: e.target.value })} />
            </label>
            <div className="uc-row">
              <input ref={file} type="file" accept="image/*" hidden onChange={async (e) => { const f = e.target.files?.[0]; e.target.value = ''; const p = f ? await shrinkPhoto(f) : null; if (p) setGift((g) => ({ ...g, photo: p })); }} />
              <button type="button" className="btn btn-secondary" onClick={() => file.current?.click()}>Use a photo of my own</button>
              {gift.photo && <button type="button" className="btn btn-secondary" onClick={() => setGift(({ photo: _gone, ...g }) => g)}>No picture</button>}
            </div>
          </div>
        </div>
      </section>

      <section className="uc-card">
        <h2 className="f6-disp">2. The unwrap</h2>
        <div className="uc-row">
          <label className="uc-inline">Who opens it <input className="input" type="text" maxLength={24} value={opener} onChange={(e) => setOpener(e.target.value)} /></label>
          <button type="button" className="btn btn-gold" data-testid="uc-unwrap" disabled={!gift.name.trim()} onClick={() => { setNow(Date.now()); setStartedAt(Date.now()); }}>{startedAt == null ? 'Unwrap it' : 'Unwrap it again'}</button>
          {startedAt != null && <span className="uc-note" data-testid="uc-clock">{(Math.min(elapsed, UNWRAP_MS) / 1000).toFixed(1)} s of {(UNWRAP_MS / 1000).toFixed(1)} · the paper comes off at {(UNWRAP_REVEAL_MS / 1000).toFixed(1)} s{elapsed >= UNWRAP_MS ? ' · the bidding would open now' : ''}</span>}
        </div>
        <div className="uc-stages">
          <figure className="uc-tv">
            <div className="uc-tv-frame" data-testid="uc-tv">{turn && <Unwrap key={startedAt} game={game} t={turn} now={now} where="tv" />}</div>
            <figcaption>The shared screen (16:9)</figcaption>
          </figure>
          <figure className="uc-phone">
            <div className="uc-phone-frame" data-testid="uc-phone">{turn && <Unwrap key={startedAt} game={game} t={turn} now={now} where="phone" />}</div>
            <figcaption>A phone</figcaption>
          </figure>
        </div>
      </section>
    </div>
  );
}

createRoot(document.getElementById('root')!).render(<StrictMode><Check /></StrictMode>);
