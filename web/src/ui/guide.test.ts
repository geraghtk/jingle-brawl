// The Play anywhere guide (web/public/play-anywhere.html) says what the code says about playing apart: its table of
// games and its lists of room duels come from the same ratings as Setup's remote preset (core/minigames/remote.ts).
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ON_CAMERA_ROOM_GAMES, REMOTE_GAMES, ROOM_GAMES } from '../core/minigames/remote';

const ROOT = resolve(__dirname, '../../..');
const read = (f: string) => readFileSync(join(ROOT, f), 'utf8');
const GUIDE = read('web/public/play-anywhere.html');
const text = (html: string) => html.replace(/<[^>]+>/g, ' ').replace(/&amp;/g, '&').replace(/&#39;/g, "'").replace(/\s+/g, ' ').trim();
const attr = (v: string) => v.replace(/&amp;/g, '&');

/** What each answer reads like in the table. */
const SAYS = { fine: ['Yes', 'Yes'], 'own-screen': ['Better with your own screen', 'Yes'], room: ['No', 'No'] } as const;

describe('the Play anywhere guide', () => {
  const rows = [...GUIDE.matchAll(/<tr data-game="([^"]+)" data-remote="([^"]+)">([\s\S]*?)<\/tr>/g)].map((m) => ({ id: m[1], remote: m[2], html: m[3] }));

  it('has a row for every game, rated as the code rates it, in the same order', () => {
    expect(rows.map((r) => [r.id, r.remote])).toEqual(REMOTE_GAMES.map((g) => [g.id, g.remote]));
  });

  it('names each game and says the rating in its cells', () => {
    for (const r of rows) {
      const game = REMOTE_GAMES.find((g) => g.id === r.id)!;
      expect(text(r.html.match(/<th[^>]*>([\s\S]*?)<\/th>/)![1]), r.id).toContain(game.label);
      const cells = [...r.html.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((m) => text(m[1]));
      expect(cells, r.id).toEqual([...SAYS[game.remote]]);
    }
  });

  it('lists the room duels that work on camera, and the ones that do not', () => {
    expect([...GUIDE.matchAll(/data-room-game="([^"]+)"/g)].map((m) => attr(m[1]))).toEqual(ON_CAMERA_ROOM_GAMES);
    expect([...GUIDE.matchAll(/data-room-only="([^"]+)"/g)].map((m) => attr(m[1]))).toEqual(ROOM_GAMES.filter((g) => g.remote === 'room').map((g) => g.name));
  });

  it('is linked from the front page, the rules and the console', () => {
    expect(read('web/index.html')).toContain('href="/play-anywhere.html"');
    expect(read('web/public/rules.html')).toContain('href="play-anywhere.html"');
    expect(read('web/404.html')).toContain('href="/play-anywhere.html"');
    expect(read('web/src/host/Sidebar.tsx')).toContain('href="play-anywhere.html"');
    expect(read('web/src/host/Setup.tsx')).toContain('href="play-anywhere.html"');
  });

  it('has one h1 and never skips a heading level', () => {
    const levels = [...GUIDE.matchAll(/<h([1-6])\b/g)].map((m) => Number(m[1]));
    expect(levels.filter((l) => l === 1)).toHaveLength(1);
    levels.forEach((l, i) => { if (i) expect(l - levels[i - 1], `h${levels[i - 1]} then h${l}`).toBeLessThanOrEqual(1); });
  });
});
