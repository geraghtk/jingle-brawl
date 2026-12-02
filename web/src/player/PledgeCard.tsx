// The lobby on a night of gifts entered beforehand (a video call: core/pledge.ts): this phone says what its player
// is giving: a name, a line about it and a photo if they like. They can paste a shop's link and have the room
// server read the page for them (the phone never contacts the shop); whatever comes back is theirs to check and
// change before it goes in. Nobody else sees the gift until it is unwrapped, and nobody sees who gave it until the
// night is over. A picture is shrunk here, on the phone, before it is sent: a small JPEG and nothing else.
import { useRef, useState } from 'react';
import type { ChangeEvent } from 'react';
import { clipWords, PHOTO_MAX, PLEDGE_ABOUT_MAX, PLEDGE_NAME_MAX } from '../core/pledge';
import { readGiftLink } from '../net/api';
import { usePlayer } from './PlayerContext';
import { loadSession } from './session';
import '../ui/unwrap.css';

/** A picked, taken or fetched picture as a small JPEG data URL (null: it could not be read). */
export async function shrinkPhoto(file: Blob, side = 480): Promise<string | null> {
  try {
    const bmp = await createImageBitmap(file);
    for (const [px, q] of [[side, 0.72], [side, 0.55], [360, 0.5], [280, 0.45]] as const) {
      const k = Math.min(1, px / Math.max(bmp.width, bmp.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(bmp.width * k));
      canvas.height = Math.max(1, Math.round(bmp.height * k));
      const c = canvas.getContext('2d');
      if (!c) return null;
      c.fillStyle = '#fff';
      c.fillRect(0, 0, canvas.width, canvas.height);
      c.drawImage(bmp, 0, 0, canvas.width, canvas.height);
      const url = canvas.toDataURL('image/jpeg', q);
      if (url.length <= PHOTO_MAX) return url;
    }
    return null;
  } catch { return null; }
}

/** A picture the server fetched (a data URL of a JPEG, PNG or WebP) as a blob the phone can shrink. Anything else: null. */
export function pictureBlob(dataUrl: string | undefined): Blob | null {
  const m = /^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/]+=*)$/.exec(dataUrl || '');
  if (!m) return null;
  try {
    const bin = atob(m[2]);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type: m[1] });
  } catch { return null; }
}

type State = 'idle' | 'busy' | 'saved' | 'failed' | 'badpic';

export function PledgeCard() {
  const { game, me, room, send } = usePlayer();
  const mine = game.pledges?.[me];
  const [name, setName] = useState(mine?.name ?? '');
  const [about, setAbout] = useState(mine?.about ?? '');
  const [photo, setPhoto] = useState<string | undefined>(mine?.photo);
  const [state, setState] = useState<State>(mine?.name ? 'saved' : 'idle');
  const [link, setLink] = useState('');
  const [reading, setReading] = useState<{ s: 'idle' | 'busy' | 'read' } | { s: 'no'; why: string }>({ s: 'idle' });
  const file = useRef<HTMLInputElement>(null);
  const clean = name.trim().slice(0, PLEDGE_NAME_MAX);
  const cleanAbout = about.trim().slice(0, PLEDGE_ABOUT_MAX);
  const changed = clean !== (mine?.name ?? '') || cleanAbout !== (mine?.about ?? '') || photo !== mine?.photo;
  const pick = async (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    const small = await shrinkPhoto(f);
    if (!small) { setState('badpic'); return; }
    setPhoto(small);
    setState('idle');
  };
  /** The room server reads the shop's page; what it finds fills the card, for the player to check and change. */
  const read = async () => {
    const token = loadSession()?.token;
    if (!link.trim() || reading.s === 'busy') return;
    if (!token) { setReading({ s: 'no', why: 'This phone has lost its seat. Reload the page' }); return; }
    setReading({ s: 'busy' });
    try {
      const r = await readGiftLink(room, token, link.trim());
      if (!r.ok) { setReading({ s: 'no', why: r.error }); return; }
      setName(clipWords(r.name, PLEDGE_NAME_MAX));
      setAbout(clipWords(r.about || '', PLEDGE_ABOUT_MAX));
      const blob = pictureBlob(r.image);
      const small = blob ? await shrinkPhoto(blob) : null;
      if (small) setPhoto(small);
      setState('idle');
      setReading({ s: 'read' });
    } catch (e) { setReading({ s: 'no', why: (e as Error).message || 'That did not go through' }); }
  };
  const save = async () => {
    if (!clean || state === 'busy') return;
    setState('busy');
    setState((await send({ type: 'pledge_gift', name: clean, ...(cleanAbout ? { about: cleanAbout } : {}), ...(photo ? { photo } : {}) })) ? 'saved' : 'failed');
  };
  return (
    <section className={`pledge${mine?.name && !changed ? ' done' : ''}`} aria-labelledby="pledge-h" data-testid="pledge-card">
      <div className="pledge-title" id="pledge-h">{mine?.name ? 'Your gift is in' : 'What are you giving?'}</div>
      <p className="pledge-line">Tonight's gifts are unwrapped on screen. Only you can see yours until it is opened, and nobody is told it was from you until the end.</p>
      <div className="pledge-link">
        <input className="input" type="url" inputMode="url" autoComplete="off" autoCapitalize="none" spellCheck={false} placeholder="Paste a shop link (optional)" aria-label="A shop link for your gift"
          data-testid="pledge-link" value={link} onChange={(e) => { setLink(e.target.value); if (reading.s !== 'busy') setReading({ s: 'idle' }); }} />
        <button type="button" className="btn btn-secondary" data-testid="pledge-read" aria-label="Read the link" disabled={!link.trim() || reading.s === 'busy'} onClick={read}>{reading.s === 'busy' ? '…' : 'Go'}</button>
      </div>
      {reading.s === 'read' && <p className="pledge-note" role="status" data-testid="pledge-link-read">Filled in from the page. Check it, shorten it if you like, then put it in the sack.</p>}
      {reading.s === 'no' && <p className="pledge-error" role="alert" data-testid="pledge-link-error">{reading.why}. Type the name and add a photo instead.</p>}
      <p className="pledge-or">Or type it yourself</p>
      <div className="pledge-row">
        {photo ? <img className="pledge-pic" src={photo} alt="Your gift" data-testid="pledge-photo" /> : <span className="pledge-pic none" aria-hidden>🎁</span>}
        <input className="input" type="text" autoComplete="off" enterKeyHint="done" placeholder="Fuzzy socks" aria-label="Your gift's name" maxLength={PLEDGE_NAME_MAX}
          data-testid="pledge-name" value={name} onChange={(e) => { setName(e.target.value); setState('idle'); }} />
      </div>
      <input className="pledge-about" type="text" autoComplete="off" placeholder="A line about it (optional)" aria-label="A line about your gift" maxLength={PLEDGE_ABOUT_MAX}
        data-testid="pledge-about" value={about} onChange={(e) => { setAbout(e.target.value); setState('idle'); }} />
      <input ref={file} className="pledge-file" type="file" accept="image/*" data-testid="pledge-file" tabIndex={-1} aria-hidden onChange={pick} />
      <div className="pledge-acts">
        <button type="button" className="btn btn-secondary" data-testid="pledge-pick" onClick={() => file.current?.click()}>{photo ? 'Change photo' : 'Add a photo'}</button>
        <button type="button" className="btn btn-primary" data-testid="pledge-save" disabled={!clean || state === 'busy' || (!changed && !!mine?.name)} onClick={save}>{mine?.name ? 'Save' : 'Put it in the sack'}</button>
      </div>
      {state === 'saved' && !changed && <p className="pledge-saved" role="status" data-testid="pledge-saved">✓ In the sack. You can change it until the night starts.</p>}
      {state === 'failed' && <p className="pledge-error" role="alert">That did not go through. Try again.</p>}
      {state === 'badpic' && <p className="pledge-error" role="alert">That picture could not be used. Try another, or go without.</p>}
    </section>
  );
}
