import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { Group, Mesh } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { addTown, TOWN_URL } from './winterTown';

describe('the painted winter skyline', () => {
  it('tiles the exported mesh behind the whole race and the ring, sharing geometry', async () => {
    const bytes = readFileSync(join(__dirname, '../../public', TOWN_URL));
    const gltf = await new GLTFLoader().parseAsync(Uint8Array.from(bytes).buffer, '');
    const load = vi.spyOn(GLTFLoader.prototype, 'loadAsync').mockResolvedValue(gltf);
    try {
      for (const length of [0, 62]) {
        const town = new Group();
        addTown(town, length, () => false);
        await Promise.resolve();
        expect(load).toHaveBeenCalledWith(TOWN_URL);
        const rows = town.children as Mesh[];
        expect(rows.length).toBeGreaterThanOrEqual(3);
        expect(rows[0].geometry.hasAttribute('color')).toBe(true);
        expect(rows[0].geometry.boundingBox!.getSize(rows[0].position.clone()).x).toBeGreaterThanOrEqual(24);
        expect(rows.every(row => row.geometry === rows[0].geometry && row.position.z < -6 && !row.castShadow)).toBe(true);
        expect(rows[0].position.x).toBeLessThan(-12);
        expect(rows.at(-1)!.position.x).toBeGreaterThan(length + 12);
      }
      const closed = new Group();
      addTown(closed, 62, () => true);
      await Promise.resolve();
      expect(closed.children).toHaveLength(0);
    } finally {
      load.mockRestore();
    }
  });
});
