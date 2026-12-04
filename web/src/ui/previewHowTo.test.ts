// The prototype games' briefing lines (PREVIEW_HOW_TO in Briefing.tsx, read from its source like rulesPages.test.ts:
// importing it would pull in sound and CSS): three short lines for each prototype, kept out of HOW_TO (whose every
// line must be on the rules page), the briefing reads them, and the screens have a stage and a card for each.
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { previewGames } from '../core/minigames/registry';

const ROOT = resolve(__dirname, '../../..');
const read = (f: string) => readFileSync(join(ROOT, f), 'utf8');
const SRC = read('web/src/ui/Briefing.tsx');

function table(name: string): Record<string, string[]> {
  const block = SRC.match(new RegExp(`export const ${name}[^=]*=\\s*\\{([\\s\\S]*?)\\n\\};`))?.[1];
  if (!block) throw new Error(`${name} not found in Briefing.tsx`);
  const out: Record<string, string[]> = {};
  for (const m of block.matchAll(/(\w+):\s*\[([\s\S]*?)\]/g)) out[m[1]] = [...m[2].matchAll(/'((?:[^'\\]|\\.)*)'/g)].map((x) => x[1]);
  return out;
}

describe('the prototypes\' briefing', () => {
  const ids = previewGames().map((d) => d.id);
  it('has three short lines for each prototype, in words a player reads', () => {
    const lines = table('PREVIEW_HOW_TO');
    expect(Object.keys(lines).sort()).toEqual([...ids].sort());
    for (const id of ids) {
      expect(lines[id], id).toHaveLength(3);
      for (const line of lines[id]) {
        expect(line.length, line).toBeLessThanOrEqual(130);
        expect(line, line).not.toMatch(/—|\bTV\b|night|evening/i);
      }
      expect(lines[id].join(' ')).toContain('shared screen');
    }
  });
  it('is not in HOW_TO (the rules page carries every line of that), and the briefing falls back to it', () => {
    const real = table('HOW_TO');
    for (const id of ids) expect(real[id], id).toBeUndefined();
    expect(SRC).toContain('HOW_TO[av.gameId] || PREVIEW_HOW_TO[av.gameId] ||');
  });
  it('each prototype has a stage on the shared screen and a card on the phone', () => {
    const stages = read('web/src/host/ArenaStage.tsx'), cards = read('web/src/player/GameScreen.tsx');
    for (const id of ids) {
      expect(stages, id).toMatch(new RegExp(`${id}: TowerProtoStage`));
      expect(cards, id).toMatch(new RegExp(`${id}: TowerProtoCard`));
    }
  });
});
