import { afterEach, describe, expect, it } from 'vitest';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { buffersOf, MOMENT_IDS, MOMENTS, plan, setSfxLoader, setSfxRandom, TAKES, warmSfx } from './sfx';
import type { MomentId, Take } from './sfx';
import { CUE_NAMES } from './sound';

const SFX = new URL('../../public/sfx/', import.meta.url);
const sfxDir = decodeURIComponent(SFX.pathname).replace(/^\/([A-Za-z]:)/, '$1');
const LICENCES = ['CC0', 'Sonniss GDC', 'Gamemaster Audio'];
/** Every shipped recording together (takes on trial in takes/ are not shipped). */
const BUDGET_BYTES = 1_500_000;
/** The longest a recording may run, and the moments allowed longer (none yet). */
const MAX_SECONDS = 2;

const fakeBuffer = (file: string) => ({ file, duration: 0.3 }) as unknown as AudioBuffer;
const flush = () => new Promise((r) => setTimeout(r, 0));
afterEach(() => { setSfxLoader(); setSfxRandom(); });

describe('the moments', () => {
  it('each moment says who hears it, and plays real cues until a recording is picked', () => {
    expect(MOMENT_IDS.length).toBeGreaterThan(80);
    for (const id of MOMENT_IDS) {
      const m = MOMENTS[id];
      expect(['tv', 'phone', 'both'], id).toContain(m.where);
      for (const [cue, p = 1, l = 1] of m.synth) {
        expect(CUE_NAMES, id).toContain(cue);
        expect(p, id).toBeGreaterThan(0); expect(l, id).toBeGreaterThan(0); expect(l, id).toBeLessThanOrEqual(1);
      }
    }
  });

  it('every screen names a moment: no screen plays a synth cue straight', () => {
    const src = new URL('../', import.meta.url);
    const root = decodeURIComponent(src.pathname).replace(/^\/([A-Za-z]:)/, '$1');
    const allowed = new Set(['ui/sfx.ts', 'ui/sound.ts', 'ui/music.ts']);
    const bad: string[] = [];
    const walk = (dir: string) => {
      for (const f of readdirSync(join(root, dir))) {
        const rel = dir ? `${dir}/${f}` : f;
        if (statSync(join(root, rel)).isDirectory()) { if (f !== 'soundcheck') walk(rel); continue; }
        if (!/\.tsx?$/.test(f) || /\.test\.tsx?$/.test(f) || allowed.has(rel)) continue;
        const text = readFileSync(join(root, rel), 'utf8');
        if (/import \{[^}]*\bplay\b[^}]*\} from '[./]*(ui\/)?sound'/.test(text)) bad.push(rel);
      }
    };
    walk('');
    expect(bad).toEqual([]);
  });

  it('with nothing picked a moment plays its cues: the caller\'s pitch on top of each, unless it is fixed', () => {
    setSfxLoader(undefined, {});
    expect(plan('mecha.smashed', 0.84)).toEqual({ synth: [['clank', 0.8 * 0.84, 1], ['pass', 0.7, 1]] });
    expect(plan('towers.died', 1, 0.5)).toEqual({ synth: [['tick', 0.6, 0.3]] });
    expect(plan('party.join')).toEqual({ synth: [] });                 // new: silent until a recording is picked
  });

  it('a picked recording plays once it has loaded (the synth until then), one of its takes at random', async () => {
    const takes: Partial<Record<MomentId, Take[]>> = {
      'knockout.hit': [{ file: 'a.mp3', from: 'test', licence: 'CC0' }, { file: 'b.mp3', from: 'test', licence: 'CC0' }],
      'whack.elf': [{ file: 'c.mp3', from: 'test', licence: 'CC0' }],
    };
    const asked: string[] = [];
    setSfxLoader(async (f) => { asked.push(f); return fakeBuffer(f); }, takes);
    expect('synth' in plan('knockout.hit')).toBe(true);
    warmSfx('tv');
    warmSfx('tv');                                                    // once
    expect(asked).toEqual(['a.mp3', 'b.mp3']);                         // the shared screen fetches its own, not the phone's
    await flush();
    setSfxRandom(() => 0.99);
    const p = plan('knockout.hit', 1.2, 0.5);
    expect(p).toMatchObject({ pitch: 1.2, level: 0.5 });
    expect(((p as unknown as { buffer: { file: string } }).buffer).file).toBe('b.mp3');
    expect(buffersOf('whack.elf')).toEqual([]);
    warmSfx('phone');
    expect(asked).toEqual(['a.mp3', 'b.mp3', 'c.mp3']);
  });

  it('a recording that fails to load leaves the synth playing', async () => {
    setSfxLoader(async () => { throw new Error('404'); }, { 'party.unwrap': [{ file: 'gone.mp3', from: 'test', licence: 'CC0' }] });
    warmSfx('tv');
    await flush();
    expect(plan('party.unwrap')).toEqual({ synth: [['ding', 1, 1]] });
  });
});

describe('the shipped recordings', () => {
  const files = Object.entries(TAKES).flatMap(([id, ts]) => (ts ?? []).map((t) => ({ id, ...t })));

  it('each picked file exists, is short, comes from an allowed library and is listed in SOURCES.md', () => {
    const sources = existsSync(join(sfxDir, 'SOURCES.md')) ? readFileSync(join(sfxDir, 'SOURCES.md'), 'utf8') : '';
    for (const t of files) {
      expect(MOMENT_IDS, t.id).toContain(t.id);
      expect(existsSync(join(sfxDir, t.file)), t.file).toBe(true);
      expect(t.file, t.file).toMatch(/^[a-z0-9-]+\/[a-z0-9-]+\.mp3$/);
      expect(LICENCES, t.file).toContain(t.licence);
      expect(t.from.length, t.file).toBeGreaterThan(0);
      expect(sources, t.file).toContain(t.file);
      // 96 kbps mono: about 12 kB a second
      expect(statSync(join(sfxDir, t.file)).size, t.file).toBeLessThan(MAX_SECONDS * 12_000 + 4_000);
    }
  });

  it('every shipped recording together stays within the budget a phone downloads', () => {
    let total = 0;
    const walk = (dir: string) => {
      if (!existsSync(dir)) return;
      for (const f of readdirSync(dir)) {
        const p = join(dir, f);
        if (statSync(p).isDirectory()) { if (f !== 'takes') walk(p); } else if (f.endsWith('.mp3')) total += statSync(p).size;
      }
    };
    walk(sfxDir);
    expect(total).toBeLessThan(BUDGET_BYTES);
  });
});
