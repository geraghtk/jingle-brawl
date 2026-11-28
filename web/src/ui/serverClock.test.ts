// Every countdown a screen shows runs on the room's clock (net/hooks useServerNow / useServerOffset), never on the
// device's own: a console whose clock was a few seconds off showed the Draw Off ending at a different moment from the
// TV (found in the 2026-11-27 sweep). A countdown computed straight from Date.now() against a deadline fails here.
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '..');
const RAW = /(Ends?At|endsAt|deadline)[^;\n]*-\s*Date\.now\(\)/;

describe('countdowns use the room clock', () => {
  it('no screen subtracts the device clock from a deadline', () => {
    const bad: string[] = [];
    for (const d of ['host', 'player', 'ui', 'tv']) {
      let names: string[] = [];
      try { names = readdirSync(join(ROOT, d), { recursive: true }).map(String); } catch { continue; }
      for (const f of names.filter((n) => /\.tsx?$/.test(n) && !n.includes('.test.'))) {
        readFileSync(join(ROOT, d, f), 'utf8').split(/\r?\n/).forEach((l, i) => { if (RAW.test(l)) bad.push(`${d}/${f}:${i + 1}`); });
      }
    }
    expect(bad).toEqual([]);
  });
  it('the check catches the old Draw Off timer', () => {
    expect(RAW.test('Math.ceil(((endsAt || 0) - Date.now()) / 1000)')).toBe(true);
    expect(RAW.test('(mg.phaseEndsAt || 0) - (Date.now() + offset)')).toBe(false);
  });
});
