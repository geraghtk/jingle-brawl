import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { CLASH_PATHS, DEFENDERS, defenderArt } from '../core/minigames/engines/paths';
import { VILLAGE_MAPS } from '../core/minigames/towerproto/maps';
import { MAP_COUNT } from '../core/minigames/towerproto/view';
import { toyArt, towerArt, VILLAGE_ART, villageMap } from './villageArt';

const file = (src: string) => resolve(__dirname, `../../public${src}`);

describe("the village's pictures (Elf Snowball Chaos)", () => {
  it('every picture the village draws is in web/public/art/village', () => {
    for (const name of VILLAGE_ART) expect(existsSync(file(`/art/village/${name}.webp`)), name).toBe(true);
    expect(existsSync(file(villageMap()))).toBe(true);
    expect(villageMap(0)).toBe('/art/village/map.webp');
    // every map a game can pick is painted
    expect(MAP_COUNT).toBe(VILLAGE_MAPS.length + 1);
    for (const m of VILLAGE_MAPS) expect(existsSync(file(villageMap(m.id))), `map ${m.id}`).toBe(true);
  });
  it('every toy in the rules has a picture for each team, and every launcher its own tower', () => {
    for (const kind of Object.keys(CLASH_PATHS.units)) {
      const red = toyArt(kind, 0), green = toyArt(kind, 1);
      expect(red.src, kind).toMatch(/-red\.webp$/);
      expect(green.src, kind).toMatch(/-green\.webp$/);
      expect(red.src.includes(kind) || kind === 'soldier', kind).toBe(true);
      expect(existsSync(file(red.src)) && existsSync(file(green.src)), kind).toBe(true);
      expect(red.h).toBeGreaterThan(3);
    }
    const towers = Object.keys(CLASH_PATHS.weapons).map((w) => towerArt(w));
    expect(new Set(towers).size).toBe(towers.length);                 // each launcher looks different
    for (const src of towers) { expect(src).not.toBe(towerArt()); expect(existsSync(file(src)), src).toBe(true); }
  });
  it('every defender has a picture in each team\'s colour', () => {
    for (const k of DEFENDERS) for (const side of [0, 1]) expect(existsSync(file(defenderArt(k, side))), `${k} ${side}`).toBe(true);
  });
  it('a post nobody stands on is a bare tower, and an unknown toy or launcher still gets a picture', () => {
    expect(towerArt()).toBe('/art/village/tower.webp');
    expect(towerArt('trebuchet')).toBe('/art/village/tower.webp');
    expect(toyArt('dragon', 1).src).toBe('/art/village/soldier-green.webp');
    expect(toyArt('brute', 0).h).toBeGreaterThan(toyArt('mouse', 0).h);
  });
});
