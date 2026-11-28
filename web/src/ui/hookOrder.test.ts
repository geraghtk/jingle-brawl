// React needs a component's hooks called in the same order on every render. A hook after an early return breaks that
// as soon as the early return is taken on one render and not the next (RobotCard's side buzz did, 2026-11-27: a phone
// that got its seat while the card was up). This reads every component file and flags a top-level hook call that
// comes after an early return in the same function (a two-space `use...(` after a four-space `return`).
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '..');
const files = ['host', 'player', 'ui', 'tv'].flatMap((d) => {
  try { return readdirSync(join(ROOT, d), { recursive: true }).map(String).filter((f) => f.endsWith('.tsx')).map((f) => join(ROOT, d, f)); }
  catch { return []; }
});

export function hooksAfterReturn(src: string): string[] {
  const out: string[] = [];
  let fn = '', returned = false, inIf = false;
  for (const line of src.split(/\r?\n/)) {
    const start = line.match(/^(?:export )?function (\w+)/);
    if (start) { fn = start[1]; returned = false; inIf = false; continue; }
    if (/^ {2}(?:\} else )?if \(.*\{\s*$/.test(line)) inIf = true;        // a block at the component's top level
    else if (/^ {2}\}/.test(line)) inIf = false;
    if ((inIf && /^ {4}return\b/.test(line)) || /^ {2}if \(.*\) return\b/.test(line)) returned = true;
    if (returned && /^ {2}(?:const [^=]+= )?use[A-Z]\w*\(/.test(line)) out.push(`${fn}: ${line.trim()}`);
  }
  return out;
}

describe('hooks run in the same order on every render', () => {
  it('the check finds a hook after an early return, and passes one before it', () => {
    expect(hooksAfterReturn('function A() {\n  if (x) {\n    return null;\n  }\n  useFoo(1);\n}')).toEqual(['A: useFoo(1);']);
    expect(hooksAfterReturn('function A() {\n  useFoo(1);\n  if (x) {\n    return null;\n  }\n}')).toEqual([]);
  });

  it('no component calls a hook after an early return', () => {
    const bad = files.flatMap((f) => hooksAfterReturn(readFileSync(f, 'utf8')).map((x) => `${f.slice(ROOT.length + 1)}: ${x}`));
    expect(bad).toEqual([]);
  });
});
