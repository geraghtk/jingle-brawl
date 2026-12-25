// Every stylesheet's braces balance. The app's CSS is bundled into one file, so one unclosed rule swallows every
// stylesheet after it: a media query that lost its closing brace in robots.css (2026-11-27 refactor) took Whack-an-Elf's
// race bars, Sketch-Off's gallery and Elf Snowball Chaos' toys with it, three games away.
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '..', '..', '..');
const cssFiles = (dir: string): string[] => readdirSync(dir, { recursive: true }).map(String)
  .filter((f) => f.endsWith('.css') && !f.includes('node_modules')).map((f) => join(dir, f));

export function braceFault(css: string): string | null {
  const s = css.replace(/\/\*[\s\S]*?\*\//g, '').replace(/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'/g, '""');
  let depth = 0, line = 1;
  for (const ch of s) {
    if (ch === '\n') line++;
    else if (ch === '{') depth++;
    else if (ch === '}' && --depth < 0) return `an extra } at line ${line}`;
  }
  return depth ? `${depth} unclosed {` : null;
}

describe('stylesheets', () => {
  it('the check finds a lost closing brace', () => {
    expect(braceFault('@media (x) { .a { b: c; }')).toBe('1 unclosed {');
    expect(braceFault('.a { b: c; } }')).toBe('an extra } at line 1');
    expect(braceFault('.a { content: "}"; }')).toBeNull();
  });
  it('every CSS file in web/ has balanced braces', () => {
    const bad = cssFiles(join(ROOT, 'web')).map((f) => [f.slice(ROOT.length + 1), braceFault(readFileSync(f, 'utf8'))]).filter(([, x]) => x);
    expect(bad).toEqual([]);
  });
});
