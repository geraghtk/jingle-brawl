// The rule pages say what the code does: every host setting has a row, every game's how-to-play lines are on
// the page word for word, the cost table follows the cost rule, the pages wear the app's tokens, and the three
// rule texts name every game and every special rule. (Read from disk, like copy.test.ts.)
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { config, DEFAULTS, minCost } from '../core/settings';
import { registered } from '../core/minigames/registry';
import { GAMES } from '../core/party';
import { duelAppInfo } from '../core/duelgame';

const ROOT = resolve(__dirname, '../../..');
const read = (f: string) => readFileSync(join(ROOT, f), 'utf8');
const RULES = read('web/public/rules.html');
const CARD = read('web/public/quick-reference.html');
const DOC = read('docs/RULES.md');

/** A page's words: no tags, entities decoded, whitespace collapsed. */
const words = (html: string) => html.replace(/<!--[\s\S]*?-->/g, ' ').replace(/<[^>]+>/g, ' ')
  .replace(/&amp;/g, '&').replace(/&#39;|&apos;/g, "'").replace(/&quot;/g, '"').replace(/&nbsp;/g, ' ')
  .replace(/\s+/g, ' ');

/** HOW_TO from Briefing.tsx, read from its source (importing it would pull in sound and CSS). */
function howTo(): Record<string, string[]> {
  const src = read('web/src/ui/Briefing.tsx');
  const block = src.match(/export const HOW_TO[^=]*=\s*\{([\s\S]*?)\n\};/)?.[1];
  if (!block) throw new Error('HOW_TO not found in Briefing.tsx');
  const out: Record<string, string[]> = {};
  for (const m of block.matchAll(/(\w+):\s*\[([\s\S]*?)\]/g)) {
    out[m[1]] = [...m[2].matchAll(/'((?:[^'\\]|\\.)*)'/g)].map((x) => x[1].replace(/\\'/g, "'"));
  }
  return out;
}

/** `--name: value` pairs of every :root block in a stylesheet. */
function rootTokens(css: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const block of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/:root\s*\{([^}]*)\}/g)) {
    for (const d of block[1].matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) out[d[1]] = d[2].trim().replace(/\s+/g, ' ');
  }
  return out;
}

describe('the rules page covers the code', () => {
  it('has a settings row for every key of DEFAULTS, and no row for a setting that does not exist', () => {
    const rows = [...RULES.matchAll(/data-setting="([^"]+)"/g)].map((m) => m[1]);
    const keys = Object.keys(DEFAULTS).filter((k) => k !== 'fullBots' && k !== 'previewGames');   // (the server's own switches: no host can set them, so the rules do not list them)
    expect(keys.filter((k) => !rows.includes(k)), 'settings without a row').toEqual([]);
    expect(rows.filter((r) => !keys.includes(r)), 'rows naming no setting').toEqual([]);
    expect(new Set(rows).size, 'a setting listed twice').toBe(rows.length);
  });

  it('carries every how-to-play line of every game, word for word', () => {
    const page = words(RULES);
    const table = howTo();
    expect(Object.keys(table).length).toBeGreaterThanOrEqual(6);
    for (const [game, lines] of Object.entries(table)) {
      for (const line of lines) expect(page, `${game}: ${line}`).toContain(line.replace(/\s+/g, ' '));
    }
  });

  it('has a cost table for Naughty 0 to 5+ that follows minCost', () => {
    const cfg = config(undefined);
    const rows = [...RULES.matchAll(/data-naughty="([^"]+)" data-cost="([^"]+)"/g)].map((m) => [m[1], m[2]] as const);
    expect(rows.map(([n]) => n)).toEqual(['0', '1', '2', '3', '4', '5+']);
    for (const [n, cost] of rows) {
      const level = parseInt(n, 10);
      expect(cost, `Naughty ${n}`).toBe(`${minCost(cfg, level)}${n.endsWith('+') ? '+' : ''}`);
      // and the number shown in the row is the same
      const shown = RULES.match(new RegExp(`data-naughty="${n.replace('+', '\\+')}"[^>]*>[\\s\\S]*?<td[^>]*>([\\s\\S]*?)</td>`))?.[1];
      expect(words(shown || '').trim(), `Naughty ${n} shown`).toBe(cost);
    }
  });

  it('has one h1 and never skips a heading level', () => {
    const levels = [...RULES.matchAll(/<h([1-6])\b/g)].map((m) => Number(m[1]));
    expect(levels.filter((l) => l === 1)).toHaveLength(1);
    expect(levels[0]).toBe(1);
    levels.forEach((l, i) => { if (i) expect(l - levels[i - 1], `h${levels[i - 1]} then h${l}`).toBeLessThanOrEqual(1); });
  });
});

describe('the pages wear the app\'s tokens', () => {
  it('pages.css :root matches frost.css :root for every token it defines', () => {
    const pages = rootTokens(read('web/public/pages.css'));
    const frost = rootTokens(read('web/src/ui/frost.css'));
    expect(Object.keys(pages).length).toBeGreaterThan(20);
    for (const [name, value] of Object.entries(pages)) expect(value, name).toBe(frost[name]);
  });
});

describe('the three rule texts name every game and every special rule', () => {
  const labels = [...registered().map((d) => d.label), ...Object.values(GAMES).map((g) => g.label), duelAppInfo('draw_off')!.label];
  const terms = ['Santa Tax', "Loser's Dividend", "Grump's Gambit", 'Reindeer Reprisal', 'Misfit Lottery', 'Party Score'];
  it.each([['docs/RULES.md', DOC], ['rules.html', words(RULES)], ['quick-reference.html', words(CARD)]])('%s', (_name, text) => {
    expect(labels.length).toBeGreaterThanOrEqual(9);
    for (const label of labels) expect(text, label).toContain(label);
    for (const term of terms) expect(text, term).toContain(term);
  });
});

describe('the rule pages set type from one scale (pages.css)', () => {
  const css = readFileSync('web/public/pages.css', 'utf8');
  it('running text and card headings use the tokens, not one-off sizes', () => {
    for (const t of ['--pg-t-label', '--pg-t-small', '--pg-t-body', '--pg-t-lead', '--pg-h3', '--pg-h4']) expect(css, t).toContain(`${t}:`);
    // the near-duplicates the tokens replaced (14.1 to 14.9 px, 16.3 to 19.2 px)
    expect(css.match(/font-size:\s*(0\.8[68]|0\.9\d?|1\.0[258]|1\.1[258]|1\.2|1\.22)rem/g)).toBeNull();
  });
  it('on a screen the quick card reads at body size and packs its cards in columns', () => {
    expect(css).toMatch(/\.qr \{ columns: 3;/);
    expect(css).toMatch(/\.qr \.card \{ font-size: var\(--pg-t-body\)/);
  });
});
