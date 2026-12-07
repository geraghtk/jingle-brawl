// The Great Gift Conveyor's pictures: every kind has a picture and a box for each of its four pieces, and the
// raccoon has its own (a missing file would draw as nothing on the belt).
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { KINDS, PARTS } from '../core/minigames/conveyor/conveyor';
import { PIECE_BOX } from './conveyorArt';

const ART = join(__dirname, '../../public/art/conveyor');

describe('the Conveyor\'s pictures', () => {
  it('has a picture and a box on the skeleton for every piece of every kind', () => {
    for (const kind of KINDS) {
      expect(PIECE_BOX[kind]?.length, kind).toBe(PARTS.length);
      for (const [k, part] of PARTS.entries()) {
        expect(existsSync(join(ART, `${kind}-${part}.webp`)), `${kind}-${part}`).toBe(true);
        const [x, y, w, h] = PIECE_BOX[kind][k];
        expect(w).toBeGreaterThan(10); expect(h).toBeGreaterThan(10);
        expect(x).toBeGreaterThan(-3); expect(y).toBeGreaterThan(-3); expect(x + w).toBeLessThan(103); expect(y + h).toBeLessThan(87);
      }
    }
  });
  it('has the raccoon', () => { expect(existsSync(join(ART, 'raccoon.webp'))).toBe(true); });
});
