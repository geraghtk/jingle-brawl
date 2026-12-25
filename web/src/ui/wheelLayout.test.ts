import { readFileSync, existsSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { contrast, INK, labelDirection, lineWidth, RIM_HOLE, ROOM_ART, ROOM_FALLBACK, SLICE_COLORS, sliceColors, splits, wheelIcon, wheelLayout } from './wheelLayout';
import { finalAngle } from './wheelMotion';
import type { WheelLayout } from './wheelLayout';

const LONG = ['Rock, Paper, Scissors', 'Some Assembly Required', 'Nutcracker Knockout', 'Mecha Santa Mayhem', 'Thumb War', 'Coin toss',
  'Elf Snowball Chaos', 'Reindeer Ring Toss', 'Pass the Gremlin', 'Whack-an-Elf', 'Sketch-Off', 'AI Art Critic', 'Staring Contest', 'Arm Wrestle',
  'Odds & Evens', 'Hot Potato'];
const names = (n: number) => Array.from({ length: n }, (_, i) => LONG[i % LONG.length]);
const rad = (d: number) => (d * Math.PI) / 180;

/** Every label inside its own slice: the text's extent checked against the slice's edges, the hub and the pegs. */
function inside(l: WheelLayout) {
  const fs = l.fontSize;
  for (const s of l.slices) {
    if (!s.lines.length) continue;
    const words = s.lines.join(' ').split(/\s+/).join('');
    expect(words, 'the whole name, nothing cut').toBe(names(l.n)[s.index].split(/\s+/).join(''));
    expect(s.lines.join(' ')).not.toMatch(/…|\.\.\./);
    if (l.mode === 'arc') {
      l.arcRadii[s.lines.length as 1 | 2].forEach((r, i) => {
        const halfAngle = (lineWidth(s.lines[i], fs) / r / 2) * (180 / Math.PI);
        expect(halfAngle * 2, `${s.lines[i]} spans less than its slice`).toBeLessThan(Math.min(l.seg, 120));
        expect(r + fs * 0.8).toBeLessThan(80);
      });
    } else {
      const len = Math.max(...s.lines.map((x) => lineWidth(x, fs)));
      const innerR = l.radialStart - len;
      expect(innerR, 'clear of the hub').toBeGreaterThan(15);
      const half = (s.lines.length * fs * 1.1) / 2;
      expect(Math.atan(half / innerR) * 2 * (180 / Math.PI), 'as thick as the slice is wide where it ends').toBeLessThan(l.seg);
    }
  }
}

describe('the duel wheel layout', () => {
  it('lays out any number of options from 1 to 16: slices tile the circle, labels fit inside their own slice', () => {
    for (let n = 1; n <= 16; n++) {
      for (const px of [230, 300, 700]) {
        const l = wheelLayout(names(n), { px });
        expect(l.slices).toHaveLength(n);
        expect(l.slices[0].start).toBe(0);
        expect(l.slices.at(-1)!.end).toBeCloseTo(360);
        l.slices.forEach((s, i) => { if (i) expect(s.start).toBeCloseTo(l.slices[i - 1].end); expect(s.mid).toBeCloseTo((s.start + s.end) / 2); });
        expect(l.mode).toBe(n <= 6 ? 'arc' : 'radial');
        expect(l.icon.size === 0 || l.icon.size >= 8, `${n} at ${px}`).toBe(true);   // an icon worth seeing, or none
        if (n <= 12) expect(l.icon.size, `${n} at ${px}`).toBeGreaterThan(0);
        inside(l);
      }
    }
  });

  it('names are set at one size on a wheel, never below 9 px; up to 12 every name shows on the shared screen and the console', () => {
    for (let n = 1; n <= 16; n++) {
      for (const px of [300, 700]) {
        const l = wheelLayout(names(n), { px });
        expect(l.fontSize * (px / 208), `${n} at ${px}`).toBeGreaterThanOrEqual(n <= 12 ? 9 - 1e-9 : 4);
        if (n <= 12) expect(l.slices.every((s) => s.lines.length > 0), `${n} at ${px}`).toBe(true);
      }
    }
  });

  it('a long name takes two lines rather than being cut; a short one stays on one', () => {
    const l = wheelLayout(['Some Assembly Required', 'Thumb War', 'Nutcracker Knockout'], { px: 700 });
    expect(l.slices[0].lines.length).toBe(2);
    expect(l.slices[1].lines).toEqual(['Thumb War']);
    expect(splits('Rock, Paper, Scissors')[1]).toEqual(['Rock, Paper,', 'Scissors']);
    expect(splits('Whack-an-Elf')[1]).toEqual(['Whack-', 'an-Elf']);
  });

  it('on a phone, 11 options still show their names (small, but at least 7 px), each with its icon', () => {
    const l = wheelLayout(names(11), { px: 230, minPx: 7 });
    expect(l.slices.filter((s) => s.lines.length).length).toBe(11);
    expect(l.fontSize * (230 / 208)).toBeGreaterThanOrEqual(7);
  });

  it('one option is a whole wheel with its name; two are halves', () => {
    const one = wheelLayout(['Coin toss']);
    expect(one.seg).toBe(360);
    expect(one.slices[0].lines).toEqual(['Coin toss']);
    expect(wheelLayout(['Thumb War', 'Arm Wrestle']).seg).toBe(180);
  });

  it('neighbouring slices never share a colour (the last touches the first), and ink type reads on every one', () => {
    for (let n = 1; n <= 16; n++) {
      const c = sliceColors(n);
      expect(c).toHaveLength(n);
      for (let i = 0; i < n; i++) if (n > 1) expect(c[i], `${n}: ${i}`).not.toBe(c[(i + 1) % n]);
      for (const x of c) expect(SLICE_COLORS).toContain(x);
    }
    for (const x of SLICE_COLORS) expect(contrast(x, INK)).toBeGreaterThan(5);
  });

  it('the slices fill the rim picture\'s hole exactly (its measured size), and every icon has its picture', () => {
    const rim = JSON.parse(readFileSync(new URL('../../public/art/wheel/rim.json', import.meta.url), 'utf8'));
    expect(RIM_HOLE).toBeCloseTo(rim.hole, 4);
    const opts = [
      ...['pass_the_gremlin', 'reindeer_ring_toss', 'gift_conveyor', 'nutcracker_knockout', 'mecha_santa', 'elf_tower_wars', 'sketch_off', 'whack_elf', 'draw_off']
        .map((app) => ({ name: app, kind: 'app' as const, app })),
      ...['Coin toss', 'Odds & Evens', 'Staring Contest', 'Pillow Fight'].map((name) => ({ name, kind: 'table' as const })),
    ];
    for (const o of opts) {
      const path = wheelIcon(o);
      expect(existsSync(new URL(`../../public/${path}`, import.meta.url)), `${o.name}: ${path}`).toBe(true);
    }
    expect(wheelIcon({ name: 'Coin toss', kind: 'table' })).toBe('art/icons/chip.webp');
    expect(wheelIcon({ name: 'Pillow Fight', kind: 'table' })).toBe(ROOM_FALLBACK);
    expect(wheelIcon({ name: 'x', kind: 'app', app: 'whack_elf' })).toBe('art/icons/mallet.webp');
    void rad;
  });

  it('a room duel gets its picture from a word in its name (any case), and anything else the plain fallback, never candy canes', () => {
    const room = (name: string) => wheelIcon({ name, kind: 'table' });
    const cases: [string, string][] = [
      ['Rock, Paper, Scissors', 'rps'], ['rock paper scissors', 'rps'], ['Thumb War', 'thumb'], ['THUMB WRESTLING', 'thumb'],
      ['Arm Wrestle', 'arm'], ['Test of Strength', 'arm'], ['Rhyme Battle', 'mic'], ['Sing-off', 'mic'], ['Tell a Joke', 'mic'],
      ['Riddle Me This', 'mic'], ['Staring Contest', 'eye'], ['Blink First', 'eye'], ['Odds & Evens', 'dice'], ['Dice Roll', 'dice'],
      ['Coin toss', 'chip'], ['Flip a coin', 'chip'],
    ];
    for (const [name, icon] of cases) expect(room(name), name).toBe(`art/icons/${icon}.webp`);
    for (const name of ['Pillow Fight', 'Hot Potato', 'Charm Offensive', 'Wrapping Race']) expect(room(name), name).toBe(ROOM_FALLBACK);
    expect(ROOM_FALLBACK).not.toMatch(/duel\.webp/);                     // (the duel sticker is the candy canes)
    expect(existsSync(new URL(`../../public/${ROOM_FALLBACK}`, import.meta.url))).toBe(true);
  });

  // The room-duel stickers (rps, thumb, arm, mic) are being made in web/public/art/icons/: this passes once they are
  // saved. Until then the wheel and the result pill show the fallback picture in their place (iconMissing in DuelWheel.tsx).
  it('PENDING ART: every room-duel sticker the mapping names is saved in web/public/art/icons/', () => {
    for (const [, icon] of ROOM_ART) expect(existsSync(new URL(`../../public/art/icons/${icon}.webp`, import.meta.url)), icon).toBe(true);
  });

  it('every name reads left to right with the wheel at rest: nothing upside down, for any count and any winner', () => {
    const mod = (a: number) => ((a % 360) + 360) % 360;
    const check = (n: number, rest: number, label: string) => {
      const l = wheelLayout(names(n), { px: 700, rest });
      for (const s of l.slices) {
        if (!s.lines.length) continue;
        const [x] = labelDirection(l.mode, s.flip, mod(s.mid + rest));
        expect(x, `${label}: slice ${s.index}`).toBeGreaterThanOrEqual(-1e-9);
      }
    };
    for (let n = 1; n <= 16; n++) {
      check(n, 0, `${n} unspun`);
      for (let index = 0; index < n; index++) for (const spunAt of [1_764_000_000_000, 1_764_000_123_457]) check(n, finalAngle({ n, index, spunAt }), `${n}/${index}`);
    }
    // the directions themselves: an arc at the top reads rightward, at the bottom it must be turned over
    expect(labelDirection('arc', false, 0)[0]).toBeCloseTo(1);
    expect(labelDirection('arc', false, 180)[0]).toBeCloseTo(-1);
    expect(labelDirection('arc', true, 180)[0]).toBeCloseTo(1);
    expect(labelDirection('radial', false, 270)[0]).toBeCloseTo(1);      // left half: rim to hub reads rightward
    expect(labelDirection('radial', true, 90)[0]).toBeCloseTo(1);        // right half: hub to rim
  });

  it('a small wheel can show pictures only (a phone with many games); and one name that cannot fit hides them all', () => {
    expect(wheelLayout(names(11), { px: 230, iconsOnly: true }).slices.every((s) => !s.lines.length)).toBe(true);
    const tight = wheelLayout(names(16), { px: 300 });
    expect(tight.slices.every((s) => !s.lines.length) || tight.slices.every((s) => s.lines.length > 0)).toBe(true);
  });
});
