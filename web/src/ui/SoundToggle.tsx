// The sound effects' on/off switch, one per device (the choice is remembered: ui/sound.ts `muted`). On the console's
// top strip and the shared screen's top bar it is a cell like its neighbours; on a phone, an icon by the chips.
// (There is no music switch: the music is not played.)
import { useState } from 'react';
import { muted, setMuted } from './sound';

export function SoundToggle({ variant = 'cell', className = '' }: { variant?: 'cell' | 'icon'; className?: string }) {
  const [off, setOff] = useState(muted);
  const flip = () => { setMuted(!off); setOff(!off); };
  const label = off ? 'Sound effects off' : 'Sound effects on';
  if (variant === 'icon') {
    return (
      <button type="button" className={`sound-icon ${className}`.trim()} data-testid="sound-toggle" data-own-sound aria-pressed={!off}
        aria-label={label} title={off ? 'Turn the sound effects on' : 'Turn the sound effects off'} onClick={flip}>{off ? '🔇' : '🔊'}</button>
    );
  }
  return (
    <button type="button" className={`cell minor sound-toggle ${className}`.trim()} data-testid="sound-toggle" data-own-sound aria-pressed={!off}
      aria-label={label} title={off ? 'Turn the sound effects on' : 'Turn the sound effects off'} onClick={flip}>
      <span className="k">Sound effects</span>
      <span className="v f6-num">{off ? 'Off' : 'On'}</span>
    </button>
  );
}
