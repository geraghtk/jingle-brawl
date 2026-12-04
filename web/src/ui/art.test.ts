// The art's mechanical rules that a unit test can keep without decoding images (none of the node image
// libraries is a dependency): every picture the app names exists, and the tools that hold the rest are there.
// The rest (sizes, an even white rim on every sticker, no grey fringe, no specks, nothing cut off by the
// canvas) is `python tools/art/audit.py --check`, run after adding or changing art (docs/DESIGN.md).
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { AVATARS } from '../core/avatars';
import { ICONS } from './icons';

const ROOT = resolve(__dirname, '../../..');
const ART = resolve(ROOT, 'web/public/art');

/** A WebP file's pixel size, read from its header (VP8 / VP8L / VP8X), with no decoder. */
function webpSize(path: string): [number, number] {
  const b = readFileSync(path);
  expect(b.toString('ascii', 0, 4) + b.toString('ascii', 8, 12), path).toBe('RIFFWEBP');
  const kind = b.toString('ascii', 12, 16);
  if (kind === 'VP8X') return [1 + b.readUIntLE(24, 3), 1 + b.readUIntLE(27, 3)];
  if (kind === 'VP8L') {
    const v = b.readUInt32LE(21);
    return [1 + (v & 0x3fff), 1 + ((v >> 14) & 0x3fff)];
  }
  return [b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff];   // 'VP8 '
}

describe('art', () => {
  it('every avatar has its sticker, 256 px square', () => {
    for (const a of AVATARS) {
      const f = resolve(ART, `avatars/${a.id}.webp`);
      expect(existsSync(f), a.id).toBe(true);
      expect(webpSize(f), a.id).toEqual([256, 256]);
    }
  });
  it('every icon is 160 px square (the imp reused as the naughty icon is the avatar, 256)', () => {
    const names = new Set([...Object.values(ICONS), 'gambit']);
    for (const f of readdirSync(resolve(ART, 'icons')).filter((n) => n.endsWith('.webp'))) {
      const name = f.replace(/\.webp$/, '');
      const want = name === 'naughty' ? 256 : 160;
      expect(webpSize(resolve(ART, 'icons', f)), name).toEqual([want, want]);
      names.delete(name);
    }
    expect([...names], 'icons the app names but has no picture for').toEqual([]);
  });
  it('the art tools are there: the audit (with --check) and the normaliser', () => {
    for (const f of ['tools/art/audit.py', 'tools/art/normalize.py', 'tools/art/gen.py', 'tools/art/prompts.json']) {
      expect(existsSync(resolve(ROOT, f)), f).toBe(true);
    }
    expect(readFileSync(resolve(ROOT, 'tools/art/audit.py'), 'utf8')).toContain('--check');
  });
  it("the sticker prompt never asks the model for a white border (ours is added by normalize.py: the model's came out one-sided)", () => {
    const style: string = JSON.parse(readFileSync(resolve(ROOT, 'tools/art/prompts.json'), 'utf8')).style;
    expect(style).toMatch(/no white border/i);
    expect(style).not.toMatch(/white sticker border all around/i);
    // (the owner: no sticker outlines from the model. Calling the picture a sticker made it draw a rim and a shadow)
    expect(style).not.toMatch(/die-cut|vinyl sticker|a sticker of/i);
    expect(style).toMatch(/not a sticker/i);
  });
});
