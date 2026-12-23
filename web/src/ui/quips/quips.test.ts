// The rotating lines are copy written as data (mascotPools.ts, screenPools.ts, core/botPools.ts): these checks keep a new
// line from breaking a screen. Limits come from each pool's comment (the layout it has to fit).
import { describe, expect, it } from 'vitest';
import { BOT_GIFTS, BOT_NAMES, DRAW_PROMPTS_MORE, SKETCH_PROMPTS_MORE } from '../../core/botPools';
import { DRAW_OFF_PROMPTS } from '../../core/drawoff';
import { SKETCH_PROMPTS } from '../../core/party';
import { MASCOT_LINES, OVERHEARD_LINES } from './mascotPools';
import { AWARD_BLURBS, SCREEN_LINES } from './screenPools';
import type { ScreenSpot } from './screenPools';

/** [most characters in a line (a {name} and a "|" not counted), fewest lines in the pool]. */
const LIMITS: Record<ScreenSpot, [number, number]> = {
  bidTitle: [20, 16], bidLocked: [22, 16], bidLockedSub: [60, 16], bidPassed: [22, 16],
  revealKicker: [20, 16], revealTitle: [26, 16], noBidsTitle: [30, 10], allBidsIn: [22, 14], lockingIn: [22, 16], bidHelp: [50, 16],
  betweenTurns: [22, 16], unwrapSticker: [14, 16], drawnKicker: [22, 16],
  inTheBag: [28, 16], inTheBagSub: [60, 16], haveGift: [28, 16], haveGiftSub: [70, 16], youWereDrawn: [28, 6], waitingForBids: [60, 16], duelStart: [40, 10],
  verdictWin: [12, 16], verdictLose: [12, 16], verdictWinChip: [36, 16], verdictLoseChip: [36, 16], verdictLoseNoReprisal: [36, 15],
  gameWon: [18, 16], gameLost: [18, 15], gameMadeIt: [18, 10], tooClose: [18, 10], nowForReal: [20, 10], thatWasPractice: [24, 10],
  lobbyWaitingTv: [40, 6], lobbyJustYou: [30, 6], lobbyWaitingHost: [50, 6], lobbyTagline: [48, 6],
  drawOffSharpening: [40, 6], drawOffJudging: [40, 10], drawOffStages: [40, 3],
  stealTitle: [30, 9], reprisalTitle: [30, 10], yieldTitle: [30, 10],
  finalKicker: [20, 6], finalTitle: [26, 6], thanks: [56, 6], notFound: [32, 6], reconnecting: [80, 6],
};
const NAME_POOLS = new Set<string>(['stealTitle', 'reprisalTitle', 'yieldTitle']);
const spots = Object.keys(SCREEN_LINES) as ScreenSpot[];

const EMOJI = /\p{Extended_Pictographic}/u;
const DASH = /—|\s–\s/;
const THE_TV = /\bTV\b/i;
const bare = (l: string) => l.replace(/\{name\}/g, '').replace(/\|/g, '');

describe('screen lines (ui/quips/screenPools.ts)', () => {
  it('every spot has a limit, and every pool is big enough', () => {
    expect([...spots].sort()).toEqual(Object.keys(LIMITS).sort());
    for (const s of spots) expect(SCREEN_LINES[s].length, s).toBeGreaterThanOrEqual(LIMITS[s][1]);
  });
  it('no line repeats in a pool, or turns up in two pools', () => {
    const owner = new Map<string, string>();
    for (const s of spots) {
      expect(new Set<string>(SCREEN_LINES[s]).size, s).toBe(SCREEN_LINES[s].length);
      for (const l of SCREEN_LINES[s]) { expect(owner.get(l) ?? s, `"${l}" is in ${owner.get(l)} and ${s}`).toBe(s); owner.set(l, s); }
    }
  });
  it('every line fits its spot', () => {
    for (const s of spots) for (const l of SCREEN_LINES[s]) expect(bare(l).length, `${s}: ${l}`).toBeLessThanOrEqual(LIMITS[s][0]);
  });
  it('placeholders only where a spot fills them, and every line of such a pool uses it', () => {
    for (const s of spots) for (const l of SCREEN_LINES[s]) {
      if (NAME_POOLS.has(s)) { expect(l.startsWith('{name}'), `${s}: ${l}`).toBe(true); expect(l.replace('{name}', ''), `${s}: ${l}`).not.toMatch(/[{}]/); }
      else expect(l, `${s}: ${l}`).not.toMatch(/[{}]/);
    }
  });
  it('the title of a reveal has the two parts the app tints, and no other line has a bar', () => {
    for (const l of SCREEN_LINES.revealTitle) expect(l.split('|').length, l).toBe(2);
    for (const s of spots) if (s !== 'revealTitle') for (const l of SCREEN_LINES[s]) expect(l, `${s}: ${l}`).not.toContain('|');
  });
  it('house rules: no em dashes, no emoji, no single-character ellipsis, never "the TV"', () => {
    for (const s of spots) for (const l of SCREEN_LINES[s]) {
      expect(l, `${s}: ${l}`).not.toMatch(DASH);
      expect(l, `${s}: ${l}`).not.toMatch(EMOJI);
      expect(l, `${s}: ${l}`).not.toContain('…');
      expect(l, `${s}: ${l}`).not.toMatch(THE_TV);
    }
  });
  it('a verdict headline has no long word to break (it is set huge: no word over 8 letters)', () => {
    for (const s of ['verdictWin', 'verdictLose'] as const) for (const l of SCREEN_LINES[s]) {
      for (const w of l.split(/\s+/)) expect(w.replace(/[^A-Za-z-]/g, '').length, `${s}: ${l}`).toBeLessThanOrEqual(8);
    }
  });
});

describe('mascot lines (ui/quips/mascotPools.ts)', () => {
  const NAME_MOMENTS = ['noBids', 'gambit', 'reprisal'], CHIP_MOMENTS = ['bigBid', 'tax'];
  const fillIn = (l: string) => l.replace(/\{name\}/g, 'Alexandra-Jo').replace(/\{chips\}/g, '4 chips');
  it('every moment has at least 18 lines, none twice (in the moment or in another)', () => {
    const owner = new Map<string, string>();
    for (const [m, pool] of Object.entries(MASCOT_LINES)) {
      expect(pool.length, m).toBeGreaterThanOrEqual(18);
      for (const l of pool) { expect(owner.get(l) ?? m, `"${l}" is in ${owner.get(l)} and ${m}`).toBe(m); owner.set(l, m); }
    }
  });
  it('lines fit a bubble, follow the house rules, and use the placeholder their moment fills', () => {
    for (const [m, pool] of Object.entries(MASCOT_LINES)) for (const l of pool) {
      expect(fillIn(l).length, `${m}: ${l}`).toBeLessThanOrEqual(90);
      expect(l, `${m}: ${l}`).not.toMatch(DASH);
      expect(l, `${m}: ${l}`).not.toMatch(EMOJI);
      expect(l, `${m}: ${l}`).not.toMatch(THE_TV);
      if (NAME_MOMENTS.includes(m)) expect(l, `${m}: ${l}`).toContain('{name}');
      else if (CHIP_MOMENTS.includes(m)) expect(l, `${m}: ${l}`).toContain('{chips}');
      else expect(l, `${m}: ${l}`).not.toMatch(/\{\w+\}/);
    }
  });
  it('the overheard lines are in curly quotes, at most 80 characters, and different from each other', () => {
    expect(OVERHEARD_LINES.length).toBeGreaterThanOrEqual(60);
    expect(new Set(OVERHEARD_LINES).size).toBe(OVERHEARD_LINES.length);
    for (const l of OVERHEARD_LINES) {
      expect(l.length, l).toBeLessThanOrEqual(80);
      expect(l.startsWith('“') && l.endsWith('”'), l).toBe(true);
      expect(l, l).not.toMatch(DASH);
      expect(l, l).not.toMatch(EMOJI);
    }
  });
});

const CAN_BE_ONE = new Set(['duel_champ', 'party_star', 'deep_pockets']);

describe('award blurbs', () => {
  it('four or more each, the number only as {n}, no noun after it, short enough for the picture', () => {
    for (const [a, pool] of Object.entries(AWARD_BLURBS)) {
      expect(pool.length, a).toBeGreaterThanOrEqual(4);
      expect(new Set(pool).size, a).toBe(pool.length);
      for (const l of pool) {
        expect(l.replace(/\{n\}/g, '12').length, `${a}: ${l}`).toBeLessThanOrEqual(80);
        expect(l.replace(/\{n\}/g, ''), `${a}: ${l}`).not.toMatch(/[{}]/);
        expect(l, `${a}: ${l}`).not.toMatch(DASH);
        // (an award that can go to a count of one never has a noun after it; the others are won with two or more)
        if (CAN_BE_ONE.has(a)) expect(l, `${a}: ${l}`).not.toMatch(/\{n\}\)? (duels|chips|points|times)\b/);
      }
    }
  });
});

describe('bot words and prompts (core/botPools.ts)', () => {
  it('names: 3 to 8 letters, no two alike at the start', () => {
    expect(BOT_NAMES.length).toBeGreaterThanOrEqual(20);
    expect(new Set(BOT_NAMES).size).toBe(BOT_NAMES.length);
    expect(new Set(BOT_NAMES.map((n) => n.slice(0, 3).toLowerCase())).size).toBe(BOT_NAMES.length);
    for (const n of BOT_NAMES) expect(n, n).toMatch(/^[A-Za-z]{3,8}$/);
  });
  it('gifts fit the phone field (40); the prompts are in the games\' lists, none twice', () => {
    expect(BOT_GIFTS.length).toBeGreaterThanOrEqual(40);
    expect(new Set(BOT_GIFTS).size).toBe(BOT_GIFTS.length);
    for (const g of BOT_GIFTS) { expect(g.length, g).toBeLessThanOrEqual(40); expect(g, g).not.toMatch(DASH); }
    for (const p of SKETCH_PROMPTS_MORE) expect(SKETCH_PROMPTS, p).toContain(p);
    for (const p of DRAW_PROMPTS_MORE) expect(DRAW_OFF_PROMPTS, p).toContain(p);
    expect(new Set(SKETCH_PROMPTS).size, 'a Sketch-Off prompt twice').toBe(SKETCH_PROMPTS.length);
    expect(new Set(DRAW_OFF_PROMPTS).size, 'a Draw Off prompt twice').toBe(DRAW_OFF_PROMPTS.length);
    for (const p of [...SKETCH_PROMPTS_MORE, ...DRAW_PROMPTS_MORE]) { expect(p, p).not.toMatch(DASH); expect(p, p).not.toMatch(EMOJI); }
  });
});
