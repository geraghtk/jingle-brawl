// The docs describe the code as it is. A doc that names a file which is not there, or carries the vocabulary of an
// earlier version of the project, sends the next reader the wrong way: this fails instead. History has one home,
// CHANGELOG.md, which is the only doc these rules do not read.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '..', '..', '..');
const walk = (dir: string): string[] => (existsSync(join(ROOT, dir)) ? readdirSync(join(ROOT, dir)) : []).flatMap((f) => {
  const rel = `${dir}/${f}`;
  return statSync(join(ROOT, rel)).isDirectory() ? walk(rel) : rel.endsWith('.md') ? [rel] : [];
});

/** What a new session reads to learn the project: these also carry no dates and no story. */
const REFERENCE = ['CLAUDE.md', 'README.md', 'ROADMAP.md', ...walk('docs')];
const modelSkills = ['.agents', '.claude'].map(dir => dir + '/skills/review-game-model/SKILL.md');

it('both model review skills share one guide', () => {
  const entries = modelSkills.map(path => {
    const file = join(ROOT, path);
    const entry = readFileSync(file, 'utf8').replace(/\r\n/g, '\n');
    const target = entry.match(/\]\(([^)]+MODEL_REVIEW\.md)\)/)?.[1];
    expect(resolve(dirname(file), target ?? '')).toBe(join(ROOT, 'docs/MODEL_REVIEW.md'));
    return entry;
  });
  expect(entries[0]).toBe(entries[1]);
});

const DOCS = [...REFERENCE, ...modelSkills, 'TESTING.md', 'DEPLOY.md', 'ECONOMICS.md', 'AI_ART_CRITIC.md', 'agents/README.md',
  'tools/art/README.md', 'tools/rl/README.md', '.claude/skills/trace-mechanic/SKILL.md', '.claude/skills/test-game/SKILL.md'];

const read = (f: string) => readFileSync(join(ROOT, f), 'utf8');
const EXT = /\.(tsx?|jsx?|mjs|css|md|py|html|json|png|webp|yml|webmanifest)$/;
const TOPS = ['web/', 'server/', 'e2e/', 'docs/', 'tools/', 'agents/', 'tests/', '.claude/', '.github/'];
/** Where a path in a doc may be written from: the repo root, or the short forms the code's own comments use. */
const BASES = ['', 'web/src/', 'server/src/', 'web/src/core/', 'web/src/core/minigames/', 'web/'];

/** Backticked words that claim to be a file or folder of this repo. */
export function pathsIn(text: string): string[] {
  const out: string[] = [];
  for (const [, raw] of text.matchAll(/`([^`\n]+)`/g)) {
    const t = raw.replace(/[:#]\d+(-\d+)?$/, '');                      // a line number is not part of the path
    if (/[\s<>{}*|$=()'"?]|^https?:|^\/|\.\.\./.test(t) || !t.includes('/')) continue;
    if (EXT.test(t) || (t.endsWith('/') && TOPS.some((p) => t.startsWith(p)))) out.push(t);
  }
  return out;
}
const found = (p: string, from: string) => [...BASES, `${dirname(from)}/`].some((b) => existsSync(join(ROOT, b, p)));

describe('the docs match the repo', () => {
  it('the check reads paths the way the docs write them', () => {
    expect(pathsIn('see `web/src/core/turn.ts`, `core/turn.ts:12`, `docs/games/` and `npm run dev`, `players/{id}/chips`, `/api/rooms`'))
      .toEqual(['web/src/core/turn.ts', 'core/turn.ts', 'docs/games/']);
    expect(found('core/turn.ts', 'CLAUDE.md')).toBe(true);
    expect(found('core/no-such-file.ts', 'CLAUDE.md')).toBe(false);
  });

  it('every doc is there', () => {
    expect(DOCS.filter((f) => !existsSync(join(ROOT, f)))).toEqual([]);
  });

  it('every file a doc names exists', () => {
    const missing = DOCS.flatMap((f) => pathsIn(read(f)).filter((p) => !found(p, f)).map((p) => `${f}: ${p}`));
    expect(missing).toEqual([]);
  });

  it('every relative link goes somewhere', () => {
    const dead = DOCS.flatMap((f) => [...read(f).matchAll(/\]\((?!https?:|#|mailto:)([^)\s#]+)(#[^)]*)?\)/g)]
      .filter(([, to]) => !existsSync(join(ROOT, dirname(f), to))).map(([, to]) => `${f}: ${to}`));
    expect(dead).toEqual([]);
  });

  it('no doc speaks of what the project used to be', () => {
    const dash = String.fromCharCode(0x2014);
    const RETIRED: [string, RegExp][] = [
      ['Firebase', /firebase/i], ['the old product names', /Jingle Brawl|Yuel|Yule Duel/], ['the old villain', /grinch/i],
      ['an em dash', new RegExp(dash)], ['the retired pages', /JingleBrawlV2|\b6600\b/], ['the old name of AI Art Critic', /AI Draw Off/], ['the old names of two games', /Tower Wars|Gift Conveyor/],
    ];
    const hits = DOCS.flatMap((f) => RETIRED.filter(([, re]) => re.test(read(f))).map(([what]) => `${f}: ${what}`));
    expect(hits).toEqual([]);
  });

  it('the reference docs say what is, not when it changed', () => {
    const dated = REFERENCE.filter((f) => f !== 'docs/RULES.md').flatMap((f) =>
      read(f).split('\n').flatMap((line, i) => (/\b20\d\d-\d\d-\d\d\b/.test(line) ? [`${f}:${i + 1}`] : [])));
    expect(dated).toEqual([]);
  });

  it('the working guide stays short enough to read every time', () => {
    expect(read('CLAUDE.md').length).toBeLessThan(12_000);
  });
});
