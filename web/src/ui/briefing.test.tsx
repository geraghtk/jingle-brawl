// The opening of a mini-game at a big table (Ring Toss and Whack-an-Elf take everyone): the roster shrinks so the
// card stays on the screen, the waiting line does not list thirty names, and a series names its round.
import { CLASH_PATHS } from '../core/minigames/engines/paths';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import type { ArenaView } from '../core/minigames/runtime';
import type { Game } from '../core/types';
import { Briefing, HOW_TO, MAX_NAMED } from './Briefing';
import { BONUS_SPLASH_MS, bonusSplashUp } from './BonusBanner';

function room(n: number): { game: Game; av: ArenaView } {
  const ids = Array.from({ length: n }, (_, i) => `p${i + 1}`);
  const game = { players: Object.fromEntries(ids.map((id, i) => [id, { name: `Guest ${i + 1}`, chips: 10, connected: true }])) } as unknown as Game;
  const av = { instanceId: 'x', gameId: 'reindeer_ring_toss', mode: 'party_with_duelists', lifecycle: 'briefing', stateVersion: 1,
    participants: ids, duelists: ['p1', 'p2'], view: null, briefing: { ready: [] } } as unknown as ArenaView;
  return { game, av };
}
const draw = (n: number, more: Partial<ArenaView> = {}) => {
  const { game, av } = room(n);
  return renderToStaticMarkup(<Briefing game={game} av={{ ...av, ...more }} label="Reindeer Ring Toss" emoji="🦌" rules="" now={0} where="tv" />);
};

describe('a bonus round says so', () => {
  const round = (over: object = {}) => ({ players: {}, createdAt: 1, currentTurn: { phase: 'minigame_party', bonus: { gameId: 'whack_elf' } }, bonus: { count: 1, beganAt: 1000 }, ...over }) as unknown as Game;
  it('across the whole screen from its start, for a moment; never outside one', () => {
    expect(bonusSplashUp(round(), 1000)).toBe(true);
    expect(bonusSplashUp(round(), 1000 + BONUS_SPLASH_MS)).toBe(false);
    expect(bonusSplashUp(round({ currentTurn: { phase: 'bidding' } }), 1000)).toBe(false);
    expect(bonusSplashUp(round({ currentTurn: null }), 1000)).toBe(false);
  });
  it('then in a band over the instructions, with what it is for, on the shared screen and the phone', () => {
    const { av, game } = room(4);
    for (const where of ['tv', 'phone'] as const) {
      const html = renderToStaticMarkup(<Briefing game={{ ...game, ...round(), players: game.players }} av={av} label="Reindeer Ring Toss" emoji="🦌" rules="" now={0} where={where} />);
      expect(html).toContain('Bonus round!');
      expect(html).toContain('Party points only. No gift at stake.');
    }
    expect(draw(4)).not.toContain('Bonus round');
  });
});

describe('the opening at a big table', () => {
  it('a table of eight is drawn as ever, and everyone waited for is named', () => {
    const html = draw(8);
    expect(html).not.toContain('brief-crowd');
    expect(html).toContain('Guest 8: press Ready');
    expect(html).not.toContain(' more: press');
  });
  it('more than twelve: a smaller roster; more than twenty-four: faces only', () => {
    expect(draw(13)).toContain('brief-crowd');
    expect(draw(13)).not.toContain('brief-mob');
    expect(draw(30)).toContain('brief-crowd brief-mob');
  });
  it('the waiting line names a few and counts the rest', () => {
    const html = draw(30);
    expect(html).toContain(`Guest ${MAX_NAMED} and ${30 - MAX_NAMED} more: press Ready`);
    expect(html).not.toContain(`Guest ${MAX_NAMED + 1},`);
  });
  it('a series says which round this is and the score', () => {
    const first = draw(8, { series: { round: 1, of: 3, toWin: 2, wins: {}, over: false } });
    expect(first).toContain('Best of 3, with a new crew each round');
    const second = draw(8, { series: { round: 2, of: 3, toWin: 2, wins: { p2: 1 }, over: false } });
    expect(second).toContain('Round 2 of 3: Guest 1 0, Guest 2 1');
    expect(draw(8)).not.toContain('briefing-series');
  });
});

describe('Elf Snowball Chaos says what everything does before it starts', () => {
  const how = HOW_TO.elf_tower_wars.join(' ');
  it('how many presents each toy takes, as the rules have it', () => {
    expect([CLASH_PATHS.units.soldier.leak, CLASH_PATHS.units.mouse.leak, CLASH_PATHS.units.brute.leak, CLASH_PATHS.lives]).toEqual([1, 1, 2, 10]);
    expect(how).toContain('A soldier or a mouse takes one. A bear takes two!');
    expect(how).toContain('ten presents');
  });
  it('each launcher, the Big One and the bear', () => {
    expect(CLASH_PATHS.weapons.frost.dps).toBe(0);
    for (const w of [/Snowball hits one toy/, /Cannon hits a whole group/, /Frost does no damage: it slows/, /Big One, which hits and stuns/, /bear sent at the other tree/]) expect(how).toMatch(w);
  });
});
