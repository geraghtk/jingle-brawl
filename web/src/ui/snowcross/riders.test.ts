import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { expect, it, vi } from 'vitest';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { DEFAULT_LOOK, RIDER_KINDS } from '../../core/minigames/snowcross/view';
import { modelledRider } from './riders';
import { dressedView, packTags, panelsFor } from './fx';

it('packs four coincident labels and jump grades inside their own panel', () => {
  const pane = panelsFor(2)[1];
  const labels = [20, 64, 20, 64].map(h => ({ x: 642, y: 330, h, w: 130 }));
  const boxes = packTags(pane, labels, 1280, 720);
  for (const [i, b] of boxes.entries()) {
    expect(b.x - b.w / 2).toBeGreaterThan(640);
    expect(b.y - b.h).toBeGreaterThanOrEqual(720 * .16);
    for (const a of boxes.slice(0, i)) expect(b.y < a.y - a.h || a.y < b.y - b.h).toBe(true);
  }
});

it('dresses every exported rider, keeps just the called number and lets a hat choice override auto', async () => {
  const asset = (url: string) => readFileSync(join(__dirname, '../../../public', url));
  const loader = vi.spyOn(GLTFLoader.prototype, 'loadAsync').mockImplementation(async url =>
    new GLTFLoader().parseAsync(Uint8Array.from(asset(url)).buffer, ''));
  // Keep real GLB parsing and blob URLs. Node lacks the browser's image decoder.
  const fetchBlob = globalThis.fetch;
  vi.stubGlobal('self', globalThis);
  vi.stubGlobal('fetch', (url: string) => url.startsWith('blob:') ? fetchBlob(url) : Promise.resolve(new Response(asset(url).toString())));
  vi.stubGlobal('createImageBitmap', async (blob: Blob) => {
    const png = new DataView(await blob.arrayBuffer());
    expect(png.getUint32(0)).toBe(0x89504e47);
    return { width: png.getUint32(16), height: png.getUint32(20) };
  });
  const clubColors = {
    elf: ['pine', 'oat', 'gold'], polar_bear: ['indigo', 'honey', 'oat'],
    penguin: ['indigo'], snowman: ['indigo', 'honey'],
    gingerbread: ['pine'], reindeer: ['pine', 'honey'],
  };
  const hats = ['hat_elf', 'hat_earmuffs', 'hat_helmet', 'hat_tophat', 'hat_santa', undefined];
  try {
    for (const [i, kind] of RIDER_KINDS.entries()) {
      const look = { ...DEFAULT_LOOK, kind };
      const rider = (await modelledRider(look, '#ee2244', i % 4))!;
      const maps = new Set<THREE.Texture>();
      const names: string[] = [];
      const colors = new Set<string>();
      rider.root.traverse(o => {
        if (o instanceof THREE.Mesh) {
          colors.add(o.material.name);
          if (o.material.map) {
            expect(o.geometry.getAttribute('uv')).toBeDefined();
            expect(o.material.map.image).toMatchObject({ width: 128, height: 128 });
            maps.add(o.material.map);
          }
        }
        if (o instanceof THREE.Mesh && /^lane/.test(o.material.name)) names.push(o.material.name);
      });
      expect(maps.size, kind).toBe(1);
      expect([...colors]).toEqual(expect.arrayContaining(clubColors[kind]));
      expect(names).toEqual(['lane' + (1 + i % 4)]);
      expect(rider.root.getObjectByName(hats[i] ?? 'hat_pom')?.name).toBe(hats[i]);
      if (kind === 'snowman') {
        const santa = (await modelledRider({ ...look, hat: 'santa', goggles: 'none' }, '#ee2244'))!;
        // Compare the front of the fitted fur brim with the coal eyes in bind space.
        let brim = Infinity, eyes = -Infinity;
        santa.root.traverse(o => {
          if (!(o instanceof THREE.SkinnedMesh)) return;
          const fur = o.name === 'hat_santa' && o.material.name === 'trim';
          if (!fur && o.material.name !== 'dark') return;
          const pos = o.geometry.getAttribute('position');
          for (let v = 0; v < pos.count; v++) {
            if (pos.getZ(v) > -.19) continue;
            if (fur) brim = Math.min(brim, pos.getY(v));
            else eyes = Math.max(eyes, pos.getY(v));
          }
        });
        expect(Number.isFinite(brim - eyes)).toBe(true);
        expect(brim).toBeGreaterThan(eyes);
      }
      if (kind === 'elf') {
        const parts = rider.root.getObjectsByProperty('isSkinnedMesh', true) as THREE.SkinnedMesh[];
        const visible = (name: string) => parts.filter(p => (p.material as THREE.Material).name === name && p.visible).length;
        const expression = (closed: boolean) => {
          expect(visible('paint_eye')).toBe(closed ? 0 : 1);
          expect(visible('paint_white')).toBe(closed ? 0 : 1);
          expect(visible('paint_closed')).toBe(closed ? 1 : 0);
          expect(visible('paint_mouth')).toBe(1);
        };
        expression(false);
        let blinks = 0;
        for (let frame = 0; frame < 141; frame++) {
          rider.anim!.update(1 / 30);
          if (visible('paint_closed')) blinks++;
        }
        expect(blinks).toBeGreaterThanOrEqual(4);
        expect(blinks).toBeLessThanOrEqual(5);
        rider.anim!.update(.1, true);
        expression(true);
        rider.anim!.update(1, true);
        expression(true);
        rider.anim!.update(0);
        expression(false);
        const boot = rider.root.getObjectsByProperty('isSkinnedMesh', true)
          .find(o => ((o as THREE.Mesh).material as THREE.Material).name === 'leather')!;
        expect(boot).toBeDefined();
        rider.anim!.play('tuck');
        for (let frame = 0; frame < 25; frame++) {
          rider.anim!.update(1 / 24);
          rider.root.updateMatrixWorld(true);
          expect(new THREE.Box3().setFromObject(boot, true).min.y).toBeGreaterThan(0);
        }
      }
      const duel = (await modelledRider({ ...look, hat: 'pom' }, '#ee2244'))!;
      expect(duel.root.getObjectByName('hat_pom')).toBeTruthy();
      duel.root.traverse(o => {
        if (o instanceof THREE.Mesh) expect(o.material.name).not.toMatch(/^lane/);
      });
      expect(duel.made).not.toBe(rider.made);
    }
  } finally {
    loader.mockRestore();
    vi.unstubAllGlobals();
  }
});

it('keeps the same bot outfits through lane changes and preserves human and custom looks', () => {
  const order = ['a', 'b', 'c', 'd'];
  const looks = [DEFAULT_LOOK, DEFAULT_LOOK, DEFAULT_LOOK, { ...DEFAULT_LOOK, hat: 'pom' }];
  const players = { a: { isBot: true }, b: { isBot: true }, c: {}, d: { isBot: true } };
  const event = { rounds: [{ heats: [{ riders: order }] }], allLooks: Object.fromEntries(order.map((k, i) => [k, looks[i]])) };
  const v = dressedView({ event, order, looks }, players);
  expect(v.looks.map(l => l.kind)).toEqual(['polar_bear', 'penguin', 'elf', 'elf']);
  expect(v.looks[3].hat).toBe('pom');
  const next = dressedView({ event, order: ['b', 'a'] }, players);
  expect(next.looks).toEqual([v.event!.allLooks.b, v.event!.allLooks.a]);
});
