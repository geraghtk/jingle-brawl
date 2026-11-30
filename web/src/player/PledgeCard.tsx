// The lobby on a night of gifts entered beforehand (a video call: core/pledge.ts): this phone says what its player
// is giving, with a photo if they like. Nobody else sees it until it is unwrapped, and nobody sees who gave it
// until the night is over. The photo is shrunk here, on the phone, before it is sent: a small JPEG and nothing else.
import { useRef, useState } from 'react';
import type { ChangeEvent } from 'react';
import { PHOTO_MAX, PLEDGE_NAME_MAX } from '../core/pledge';
import { usePlayer } from './PlayerContext';
import '../ui/unwrap.css';

/** A picked or taken picture as a small square-ish JPEG data URL (null: it could not be read). */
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

export function PledgeCard() {
  const { game, me, send } = usePlayer();
  const mine = game.pledges?.[me];
  const [name, setName] = useState(mine?.name ?? '');
  const [photo, setPhoto] = useState<string | undefined>(mine?.photo);
  const [state, setState] = useState<'idle' | 'busy' | 'saved' | 'failed' | 'badpic'>(mine?.name ? 'saved' : 'idle');
  const file = useRef<HTMLInputElement>(null);
  const clean = name.trim().slice(0, PLEDGE_NAME_MAX);
  const changed = clean !== (mine?.name ?? '') || photo !== mine?.photo;
  const pick = async (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    const small = await shrinkPhoto(f);
    if (!small) { setState('badpic'); return; }
    setPhoto(small);
    setState('idle');
  };
  const save = async () => {
    if (!clean || state === 'busy') return;
    setState('busy');
    setState((await send({ type: 'pledge_gift', name: clean, ...(photo ? { photo } : {}) })) ? 'saved' : 'failed');
  };
  return (
    <section className={`pledge${mine?.name && !changed ? ' done' : ''}`} aria-labelledby="pledge-h" data-testid="pledge-card">
      <div className="pledge-title" id="pledge-h">{mine?.name ? 'Your gift is in' : 'What are you giving?'}</div>
      <p className="pledge-line">Tonight's gifts are unwrapped on screen. Only you can see yours until it is opened, and nobody is told it was from you until the end.</p>
      <div className="pledge-row">
        {photo ? <img className="pledge-pic" src={photo} alt="Your gift" data-testid="pledge-photo" /> : <span className="pledge-pic none" aria-hidden>🎁</span>}
        <input className="input" type="text" autoComplete="off" enterKeyHint="done" placeholder="Fuzzy socks" aria-label="Your gift's name" maxLength={PLEDGE_NAME_MAX}
          data-testid="pledge-name" value={name} onChange={(e) => { setName(e.target.value); setState('idle'); }} />
      </div>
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
