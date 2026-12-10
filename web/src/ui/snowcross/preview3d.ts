// The rider on the phone's wardrobe, in 3D: the look being chosen, turning slowly so every side is seen, riding on
// the spot. three.js is loaded for this only when the wardrobe opens (a dynamic import in Wardrobe.tsx); no other
// phone screen loads it.
import * as THREE from 'three';
import type { RiderLook } from '../../core/minigames/snowcross/view';
import { disposeScene } from '../toon3d';
import { buildRider, lookKey, modelledRider } from './riders';
import type { RiderModel } from './riders';

export interface RiderPreview { set(look: RiderLook, team: string): void; dispose(): void }

export function createRiderPreview(canvas: HTMLCanvasElement): RiderPreview {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.18;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
  camera.position.set(0, 1.55, 5.9);
  camera.lookAt(0, 1.08, 0);
  scene.add(new THREE.HemisphereLight(0xf4f8ff, 0xb4c2e6, 1.9));
  const sun = new THREE.DirectionalLight(0xfff0d0, 2.2);
  sun.position.set(-3, 5, 4);
  scene.add(sun);
  // a disc of snow to stand on
  const snow = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 1.7, 0.16, 40), new THREE.MeshLambertMaterial({ color: 0xffffff }));
  snow.position.y = -0.09;
  scene.add(snow);
  const turn = new THREE.Group();
  scene.add(turn);
  let model: RiderModel | null = null, want = '', raf = 0, last = 0, gone = false;

  const show = (m: RiderModel) => { if (model) turn.remove(model.root); model = m; turn.add(m.root); };
  function set(look: RiderLook, team: string) {
    const key = lookKey(look, team);
    if (key === want) return;
    want = key;
    show(buildRider(look, team));
    modelledRider(look, team)?.then((m) => { if (!gone && want === m.made) show(m); }).catch(() => { /* the built rider stays */ });
  }
  const loop = (at: number) => {
    const dt = Math.min(0.1, last ? (at - last) / 1000 : 0.016);
    last = at;
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    if (canvas.width !== Math.round(w * renderer.getPixelRatio()) || canvas.height !== Math.round(h * renderer.getPixelRatio())) {
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    // (a slow turn that lingers on the back, which is the side the race shows)
    turn.rotation.y += dt * 0.7;
    model?.anim?.mixer.update(dt);
    renderer.render(scene, camera);
    raf = requestAnimationFrame(loop);
  };
  raf = requestAnimationFrame(loop);
  return { set, dispose() { gone = true; cancelAnimationFrame(raf); disposeScene(scene, renderer); } };
}
