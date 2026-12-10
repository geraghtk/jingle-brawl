// The two teams before a North Pole Snowboard Cross knockout, on the shared screen's briefing: up to sixteen riders
// in their looks, each turning in a window of their own. One canvas and one renderer draw them all (a browser
// gives a page only a handful of 3D contexts, and the hill behind the briefing has one): the canvas lies over the
// whole block and each rider is drawn into the rectangle of their window, found from the page. three.js is loaded
// for this only when the briefing shows the teams (a dynamic import in Showcase.tsx).
import * as THREE from 'three';
import type { RiderLook } from '../../core/minigames/snowcross/view';
import { disposeScene } from '../toon3d';
import { buildRider, lookKey, modelledRider } from './riders';
import type { RiderModel } from './riders';

export interface RiderLineup {
  /** The riders, in the order of their windows: each one's look and side colour. */
  set(riders: readonly { look: RiderLook; team: string }[]): void;
  dispose(): void;
}

/** `windows()` gives the riders' windows as they are now, in order (elements inside the canvas's own box). */
export function createRiderLineup(canvas: HTMLCanvasElement, windows: () => ArrayLike<Element>): RiderLineup {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.18;
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 50);
  camera.position.set(0, 1.55, 5.9);
  camera.lookAt(0, 1.08, 0);
  scene.add(new THREE.HemisphereLight(0xf4f8ff, 0xb4c2e6, 1.9));
  const sun = new THREE.DirectionalLight(0xfff0d0, 2.2);
  sun.position.set(-3, 5, 4);
  scene.add(sun);
  // a disc of snow to stand on (the same one under every rider)
  const snow = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 1.7, 0.16, 40), new THREE.MeshLambertMaterial({ color: 0xffffff }));
  snow.position.y = -0.09;
  scene.add(snow);
  interface Spot { turn: THREE.Group; model: RiderModel | null; want: string }
  const spots: Spot[] = [];
  let raf = 0, last = 0, gone = false, odd = false, sized = '';

  const show = (spot: Spot, m: RiderModel) => { if (spot.model) spot.turn.remove(spot.model.root); spot.model = m; spot.turn.add(m.root); };
  function set(riders: readonly { look: RiderLook; team: string }[]) {
    while (spots.length < riders.length) {
      const turn = new THREE.Group();
      turn.visible = false;
      // (not all in step: each starts a little further round)
      turn.rotation.y = spots.length * 0.9;
      scene.add(turn);
      spots.push({ turn, model: null, want: '' });
    }
    while (spots.length > riders.length) scene.remove(spots.pop()!.turn);
    riders.forEach(({ look, team }, i) => {
      const spot = spots[i], key = lookKey(look, team);
      if (spot.want === key) return;
      spot.want = key;
      show(spot, buildRider(look, team));
      modelledRider(look, team)?.then((m) => { if (!gone && spot.want === m.made && spots.includes(spot)) show(spot, m); }).catch(() => { /* the built rider stays */ });
    });
  }
  const loop = (at: number) => {
    raf = requestAnimationFrame(loop);
    // (every other frame: sixteen small pictures are plenty at half the screen's rate)
    odd = !odd;
    if (odd) return;
    const dt = Math.min(0.1, last ? (at - last) / 1000 : 0.033);
    last = at;
    const box = canvas.getBoundingClientRect(), w = Math.round(box.width) || 1, h = Math.round(box.height) || 1;
    if (sized !== `${w}x${h}`) { sized = `${w}x${h}`; renderer.setSize(w, h, false); }
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);
    const wins = windows();
    spots.forEach((spot, i) => {
      // (a slow turn that lingers on the back, which is the side the race shows)
      spot.turn.rotation.y += dt * 0.7;
      spot.model?.anim?.mixer.update(dt);
      const win = wins[i];
      if (!win) return;
      const r = win.getBoundingClientRect();
      const x = Math.round(r.left - box.left), y = Math.round(r.top - box.top), ww = Math.round(r.width), hh = Math.round(r.height);
      if (ww < 2 || hh < 2 || x < 0 || y < 0 || x + ww > w + 1 || y + hh > h + 1) return;
      spots.forEach((other) => { other.turn.visible = other === spot; });
      camera.aspect = ww / hh;
      camera.updateProjectionMatrix();
      renderer.setViewport(x, h - y - hh, ww, hh);
      renderer.setScissor(x, h - y - hh, ww, hh);
      renderer.render(scene, camera);
    });
    renderer.setScissorTest(false);
  };
  raf = requestAnimationFrame(loop);
  return { set, dispose() { gone = true; cancelAnimationFrame(raf); disposeScene(scene, renderer); } };
}
