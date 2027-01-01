import { renderToStaticMarkup } from 'react-dom/server';
import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SoundToggle } from './SoundToggle';

const store = new Map<string, string>();
vi.stubGlobal('localStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) });
afterEach(() => store.clear());
const src = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8');

describe('the sound effects switch', () => {
  it('says on or off from what this device remembers, as a strip cell and as a phone icon', () => {
    expect(renderToStaticMarkup(<SoundToggle />)).toContain('Sound effects</span><span class="v f6-num">On');
    store.set('jb_muted', '1');
    const off = renderToStaticMarkup(<SoundToggle />);
    expect(off).toContain('>Off<');
    expect(off).toContain('aria-pressed="false"');
    expect(renderToStaticMarkup(<SoundToggle variant="icon" />)).toContain('aria-label="Sound effects off"');
  });
  it('is on the console strip, the shared screen and the phone; there is no music switch and no music plays', () => {
    expect(src('../host/GameScreen.tsx')).toMatch(/<SoundToggle \/>/);
    expect(src('../host/TvStage.tsx')).toMatch(/<SoundToggle asks \/>/);
    expect(src('../player/GameScreen.tsx')).toMatch(/<SoundToggle variant="icon" \/>/);
    for (const p of ['../host/GameScreen.tsx', '../host/TvStage.tsx', '../player/GameScreen.tsx']) {
      expect(src(p), p).not.toMatch(/MusicToggle|setTrack|setMusicOn/);
    }
  });
});
