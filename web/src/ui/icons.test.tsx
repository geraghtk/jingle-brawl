import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SYMBOLS } from '../core/minigames/gremlin/challenges';
import { readFileSync } from 'node:fs';
import { Glyphs, ICONS, Icon } from './icons';
import { MvpReveal } from './MvpReveal';
import type { Game } from '../core/types';

describe('icons', () => {
  it('text keeps its words; the emoji it knows become pictures whose alt is the emoji', () => {
    const html = renderToStaticMarkup(<Glyphs>{'⚔️ Duel: Ada vs Bo 🫥'}</Glyphs>);
    expect(html).toBe('<img class="yd-icon" src="art/icons/duel.webp" alt="⚔️" draggable="false"/> Duel: Ada vs Bo 🫥');
    expect(renderToStaticMarkup(<Glyphs>{'no icons here'}</Glyphs>)).toBe('no icons here');
    expect(renderToStaticMarkup(<Icon name="gambit" />)).toContain('alt="😈"');
  });
  it('every icon has its picture', () => {
    for (const name of [...new Set(Object.values(ICONS)), 'gambit', 'goat']) {
      expect(existsSync(resolve(__dirname, `../../public/art/icons/${name}.webp`)), name).toBe(true);
    }
  });
  it("the Gremlin has a picture for each mood, and memory_flash's symbols are all stickers", () => {
    for (const mood of ['calm', 'uneasy', 'unstable']) expect(existsSync(resolve(__dirname, `../../public/art/gremlin/${mood}.webp`)), mood).toBe(true);
    for (const s of SYMBOLS) expect(renderToStaticMarkup(<Glyphs>{s}</Glyphs>), s).toContain('<img');
  });
  it("the Party MVP is the G.O.A.T.: the goat is on the reveal, the champion sticker on the phone, the tally on the console and the pages", () => {
    const game = { phase: 'ended', players: { p1: { name: 'Ada', chips: 3, partyPoints: 5 }, p2: { name: 'Bo', chips: 9, partyPoints: 1 } } } as unknown as Game;
    const html = renderToStaticMarkup(<MvpReveal game={game} variant="tv" onClose={() => {}} />);
    expect(html).toContain('src="art/icons/goat.webp"');
    expect(html).toContain('alt="🐐"');
    const src = (f: string) => readFileSync(resolve(__dirname, '../..', f), 'utf8');
    expect(src('src/player/StatusCard.tsx')).toMatch(/final-champ"><Icon name="goat" \/>/);
    expect(src('src/host/TurnPanel.tsx')).toMatch(/<Icon name="goat" \/> Party MVP:/);
    expect(src('index.html')).toMatch(/class="s-goat" src="\/art\/icons\/goat\.webp"/);
    expect(src('public/quick-reference.html')).toMatch(/goat\.webp" alt="">Party Score/);
  });
});
