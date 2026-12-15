import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

/** One painted strip from tools/art/winter_town.py. Repeat in world space so both race
 * cameras see the same skyline. No outlines or shadow passes for distant scenery. */
export const TOWN_URL = '/art/winter-town.glb';
const SPAN = 24;

export function addTown(parent: THREE.Object3D, end: number, disposed: () => boolean) {
  new GLTFLoader().loadAsync(TOWN_URL).then(({ scene }) => {
    const strip = scene.children[0] as THREE.Mesh;
    if (disposed() || !strip?.isMesh || !strip.geometry.hasAttribute('color')) return;
    const race = end > 0;
    const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    for (let i = -1; i <= Math.ceil(end / SPAN) + 1; i++) {
      const row = new THREE.Mesh(strip.geometry, material);
      if (race) row.position.set(i * SPAN, -1.55, -10);
      else {
        row.scale.setScalar(.8);
        row.position.set((i * SPAN - 4) * .8, .15, -10);
      }
      parent.add(row);
    }
  }).catch(() => { /* The sky alone is enough to play. */ });
}
