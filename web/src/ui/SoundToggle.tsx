// The sound effects' on/off switch, one per device (the choice is remembered: ui/sound.ts `muted`). On the console's
// top strip and the shared screen's top bar it is a cell like its neighbours; on a phone, an icon by the chips.
// (There is no music switch: the music is not played.)
// A browser keeps a page quiet until somebody touches it. Nobody need ever touch the shared screen, so there
// (`asks`) the switch says so instead of "On", and the press that lets the sound in does not also turn it off.
import { useEffect, useRef, useState } from 'react';
import { getRig, muted, setMuted } from './sound';

/** A context that is allowed to sound takes a moment to say so: no flash of asking. */
const SETTLE_MS = 500;

/** Is the browser holding the sound back, waiting for a touch anywhere on the page? */
function useHeldBack(on: boolean): boolean {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    const ctx = on ? getRig()?.ctx : null;                // (made now, so that the first touch anywhere wakes it)
    if (!ctx) { setHeld(false); return; }
    const look = () => setHeld(ctx.state === 'suspended');
    const settle = setTimeout(look, SETTLE_MS);
    ctx.addEventListener('statechange', look);
    return () => { clearTimeout(settle); ctx.removeEventListener('statechange', look); };
  }, [on]);
  return held;
}

export function SoundToggle({ variant = 'cell', className = '', asks = false }: { variant?: 'cell' | 'icon'; className?: string; asks?: boolean }) {
  const [off, setOff] = useState(muted);
  const held = useHeldBack(asks && !off);
  const letIn = useRef(false);                            // this press found the sound held back: it is for letting it in
  const press = () => { letIn.current = held; };
  const flip = () => {
    if (letIn.current) { letIn.current = false; return; }
    setMuted(!off); setOff(!off);
  };
  const label = off ? 'Sound effects off' : held ? 'Click for sound' : 'Sound effects on';
  if (variant === 'icon') {
    return (
      <button type="button" className={`sound-icon ${className}`.trim()} data-testid="sound-toggle" data-own-sound aria-pressed={!off}
        aria-label={label} title={off ? 'Turn the sound effects on' : 'Turn the sound effects off'} onClick={flip}>{off ? '🔇' : '🔊'}</button>
    );
  }
  return (
    <button type="button" className={`cell minor sound-toggle${held ? ' held' : ''} ${className}`.trim()} data-testid="sound-toggle" data-own-sound aria-pressed={!off && !held}
      aria-label={label} title={held ? 'The browser keeps this page quiet until you click it' : off ? 'Turn the sound effects on' : 'Turn the sound effects off'} onPointerDown={press} onKeyDown={press} onClick={flip}>
      <span className="k">Sound effects</span>
      <span className="v f6-num">{off ? 'Off' : held ? 'Click for sound' : 'On'}</span>
    </button>
  );
}
