// The prototype games' briefing lines (PREVIEW_HOW_TO in Briefing.tsx, read from its source like rulesPages.test.ts:
// importing it would pull in sound and CSS): a few short lines for each prototype, kept out of HOW_TO (whose every
// line must be on the rules page), the briefing reads them, and the screens have a stage and a card for each. The
// Toy Workshop is the one there is.
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { isPreview, previewGames, registered } from '../core/minigames/registry';

const ROOT = resolve(__dirname, '../../..');
const read = (f: string) => readFileSync(join(ROOT, f), 'utf8');
const SRC = read('web/src/ui/Briefing.tsx');

function table(name: string): Record<string, string[]> {
  const block = SRC.match(new RegExp(`export const ${name}[^=]*=\\s*\\{([\\s\\S]*?)\\n?\\};`))?.[1];
  if (block == null) throw new Error(`${name} not found in Briefing.tsx`);
  const out: Record<string, string[]> = {};
  for (const m of block.matchAll(/(\w+):\s*\[([\s\S]*?)\]/g)) out[m[1]] = [...m[2].matchAll(/'((?:[^'\\]|\\.)*)'/g)].map((x) => x[1]);
  return out;
}

describe('the prototypes\' briefing', () => {
  const ids = previewGames().map((d) => d.id);
  const lines = table('PREVIEW_HOW_TO');
  it('has a few short lines for each prototype, in words a player reads, and none for a game that is not one', () => {
    expect(Object.keys(lines).sort()).toEqual([...ids].sort());
    for (const id of Object.keys(lines)) expect(isPreview(id), id).toBe(true);
    for (const id of ids) {
      expect(lines[id], id).not.toHaveLength(0);
      expect(lines[id].length, id).toBeLessThanOrEqual(6);
      for (const line of lines[id]) {
        expect(line.length, line).toBeLessThanOrEqual(130);
        expect(line, line).not.toMatch(/—|\bTV\b|night|evening/i);
      }
      expect(lines[id].join(' ')).toContain('shared screen');
    }
  });
  it('is not in HOW_TO (the rules page carries every line of that), and the briefing falls back to it', () => {
    const real = table('HOW_TO');
    for (const id of Object.keys(lines)) expect(real[id], id).toBeUndefined();
    for (const d of registered()) expect(lines[d.id], d.id).toBeUndefined();
    expect(SRC).toContain('HOW_TO[av.gameId] || PREVIEW_HOW_TO[av.gameId] ||');
  });
  it('each prototype has a stage on the shared screen and a card on the phone', () => {
    const stages = read('web/src/host/stages.ts'), cards = read('web/src/player/GameScreen.tsx');
    for (const id of ids) {
      expect(stages, id).toMatch(new RegExp(`\\b${id}: \\w+Stage\\b`));
      expect(cards, id).toMatch(new RegExp(`\\b${id}: \\w+Card\\b`));
    }
  });
});
