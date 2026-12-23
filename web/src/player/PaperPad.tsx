// AI Art Critic on paper: the duellist draws on a real page, photographs it with this phone and looks at the photo
// before it goes to the critic. The picture is redrawn on a canvas here, so what is sent is a small JPEG with none of
// the camera's own data (where and when it was taken). The phone's camera app takes it: a page over plain Wi-Fi may
// not open the camera itself.
import { useRef, useState } from 'react';
import type { ChangeEvent } from 'react';
import { Icon } from '../ui/icons';

/** Well inside what a drawing sent to the room may be (core/intents.ts MAX_DRAWING). */
const MAX_URL = 450_000;

/** A photo of a page as a JPEG data URL, turned by `quarters` (null: it could not be read). */
export async function paperPhoto(file: Blob, quarters = 0): Promise<string | null> {
  try {
    const bmp = await createImageBitmap(file);
    try {
      for (const [px, q] of [[1280, 0.8], [1280, 0.6], [1024, 0.6], [800, 0.5]] as const) {
        const k = Math.min(1, px / Math.max(bmp.width, bmp.height)), w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
        const side = quarters % 2 === 1, canvas = document.createElement('canvas');
        canvas.width = side ? h : w; canvas.height = side ? w : h;
        const c = canvas.getContext('2d');
        if (!c) return null;
        c.fillStyle = '#fff'; c.fillRect(0, 0, canvas.width, canvas.height);
        c.translate(canvas.width / 2, canvas.height / 2); c.rotate((quarters * Math.PI) / 2);
        c.drawImage(bmp, -w / 2, -h / 2, w, h);
        const url = canvas.toDataURL('image/jpeg', q);
        if (url.length <= MAX_URL) return url;
      }
      return null;
    } finally { bmp.close(); }
  } catch { return null; }
}

export function PaperPad({ late, onSend }: { late: boolean; onSend: (photo: string) => Promise<boolean> }) {
  const camera = useRef<HTMLInputElement>(null), album = useRef<HTMLInputElement>(null);
  const [shot, setShot] = useState<{ file: Blob; quarters: number; url: string } | null>(null);
  const [state, setState] = useState<'idle' | 'busy' | 'unread' | 'failed'>('idle');
  const show = async (file: Blob, quarters: number) => {
    setState('busy');
    const url = await paperPhoto(file, quarters);
    if (url) setShot({ file, quarters, url });
    setState(url ? 'idle' : 'unread');
  };
  const picked = (e: ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (f) void show(f, 0);
  };
  const submit = async () => {
    if (!shot || state === 'busy') return;
    setState('busy');
    setState((await onSend(shot.url)) ? 'idle' : 'failed');
  };
  const busy = state === 'busy';
  return (
    <div className="paper-pad" data-testid="paper-pad">
      <input ref={camera} type="file" accept="image/*" capture="environment" hidden data-testid="paper-camera" onChange={picked} />
      <input ref={album} type="file" accept="image/*" hidden data-testid="paper-album" onChange={picked} />
      {shot ? <>
        <img className="paper-shot" src={shot.url} alt="Your drawing, photographed" data-testid="paper-shot" />
        <p className="paper-tip">Can you see the whole drawing? No faces in the picture?</p>
        <button type="button" className="btn btn-primary" data-testid="paper-send" disabled={busy} onClick={submit}><Icon name="check" /> {busy ? 'One moment...' : 'Send it to the critic'}</button>
        <div className="paper-row">
          <button type="button" className="btn btn-secondary" data-testid="paper-retake" disabled={busy} onClick={() => camera.current?.click()}>Retake</button>
          <button type="button" className="btn btn-secondary" data-testid="paper-turn" disabled={busy} onClick={() => void show(shot.file, (shot.quarters + 1) % 4)}>Turn it</button>
        </div>
      </> : <>
        <p className="paper-tip">{late ? 'Fill the picture with your page, flat and in good light.' : 'Draw it on your paper. When you are finished, or when the clock runs out, photograph it here.'}</p>
        <button type="button" className={`btn ${late ? 'btn-primary' : 'btn-secondary'}`} data-testid="paper-shoot" disabled={busy} onClick={() => camera.current?.click()}><Icon name="palette" /> {busy ? 'One moment...' : late ? 'Photograph my drawing' : 'I am finished: photograph it'}</button>
        <button type="button" className="paper-album" data-testid="paper-from-album" disabled={busy} onClick={() => album.current?.click()}>Pick a photo already on this device</button>
      </>}
      {state === 'unread' && <p className="paper-error" role="alert">That picture could not be used. Try taking it again.</p>}
      {state === 'failed' && <p className="paper-error" role="alert">That did not go through. Try sending it again.</p>}
    </div>
  );
}
