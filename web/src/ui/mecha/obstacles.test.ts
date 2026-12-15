import { Box3, Mesh, Raycaster, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { ROPE } from './fx';
import { blocksLeft, chimney, iceSheet, snowBlock, STACK_H, swingBar, swingSupport, updateWall } from './obstacles';

describe('Mecha Santa course artwork', () => {
  it('builds one brass hold at every playable rung and leaves the vault clear', () => {
    for (const n of [2, 4, 6]) {
      const stack = chimney(n);
      const ray = new Raycaster(new Vector3(), new Vector3(0, 0, -1));
      for (let k = 1; k <= n; k++) {
        ray.ray.origin.set(-.5, k * STACK_H / (n+.4), 2);
        expect(ray.intersectObject(stack).length).toBeGreaterThan(0);
        ray.ray.origin.y -= .16;
        expect(ray.intersectObject(stack)).toHaveLength(0);
      }
      expect(new Box3().setFromObject(stack).max.y).toBeLessThan(STACK_H + .4);
    }
  });

  it('places the pulley on its post and the handle across both claws', () => {
    const support = new Box3().setFromObject(swingSupport());
    expect(support.min.y).toBeLessThan(0);
    expect(support.max.y).toBeGreaterThan(ROPE.pivotY);
    const moving = swingBar();
    for (const z of [-.83, .83]) {
      const ray = new Raycaster(new Vector3(-1, -ROPE.length, z), new Vector3(1, 0, 0));
      expect(ray.intersectObject(moving).length).toBeGreaterThan(0);
    }
  });

  it('marks exactly the slippery distance and keeps the icicles outside the roof edge', () => {
    for (const width of [3, 5.58, 9]) {
      const surface = iceSheet(width);
      const glaze = surface.children[0] as Mesh;
      expect(glaze.material).toMatchObject({ transparent: true, depthWrite: false });
      const bounds = new Box3().setFromObject(surface);
      expect(bounds.min.x).toBeCloseTo(-width/2);
      expect(bounds.max.x).toBeCloseTo(width/2);
      expect(bounds.max.y).toBeLessThan(.04);
      expect(bounds.min.y).toBeLessThan(-.35);
      expect(bounds.max.z).toBeGreaterThan(.97);
    }
  });

  it('cracks the next layer, tumbles each lost block once and restores the wall on reset', () => {
    const bricks = Array.from({length:12}, (_, k) => snowBlock(k));
    const visible = () => bricks.filter(b => b.block.visible).length;
    expect(blocksLeft(1, 3)).toBe(8);
    expect(blocksLeft(2, 3)).toBe(4);
    updateWall(bricks, blocksLeft(1, 4), 1200, 1000);
    expect(visible()).toBe(12);
    expect(bricks[9].block.position.y).toBeGreaterThan(1.5);
    expect(bricks[8].crack.visible).toBe(true);
    expect(bricks[5].crack.visible).toBe(false);
    updateWall(bricks, 6, 1450, 1400);
    expect(visible()).toBe(9);
    updateWall(bricks, 6, 1900, 1400);
    expect(visible()).toBe(6);
    updateWall(bricks, blocksLeft(4,4), 2000);
    expect(visible()).toBe(0);
    updateWall(bricks, 12, 2100);
    expect(visible()).toBe(12);
    expect(bricks.every(b => !b.crack.visible && b.block.scale.x === 1 && b.block.rotation.z === 0)).toBe(true);
  });
});
