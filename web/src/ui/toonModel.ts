// A model made in Blender (a .glb), drawn in the house look (ui/toon3d.ts): stepped toon shading and an ink outline.
// The approach North Pole Snowboard Cross's riders take (ui/snowcross/riders.ts), kept here for the other 3D games.
import * as THREE from 'three';

/** A toon ramp: flat steps of light and shade. */
export function ramp(steps: number[]): THREE.DataTexture {
  const t = new THREE.DataTexture(new Uint8Array(steps.flatMap((v) => [v, v, v, 255])), steps.length, 1, THREE.RGBAFormat);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
}
/** Three steps (shadow, mid, lit): clothes, paint, metal. */
export const SHADES = ramp([150, 212, 255]);
/** Two gentle steps: faces and skin. */
export const SOFT = ramp([215, 255]);

const hulls = new WeakMap<THREE.BufferGeometry, THREE.BufferGeometry>();
/** The geometry an ink outline is drawn from: the mesh's own, with one normal for every place (the average of the
 *  faces that meet there), so pushed out it does not come apart at the creases. */
export function hullOf(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  const had = hulls.get(geo);
  if (had) return had;
  const pos = geo.getAttribute('position'), nor = geo.getAttribute('normal');
  const out = geo.clone();
  if (pos && nor) {
    const sums = new Map<string, [number, number, number]>(), keys: string[] = [];
    for (let i = 0; i < pos.count; i++) {
      const k = `${Math.round(pos.getX(i) * 2000)},${Math.round(pos.getY(i) * 2000)},${Math.round(pos.getZ(i) * 2000)}`;
      keys.push(k);
      const s2 = sums.get(k) || [0, 0, 0];
      s2[0] += nor.getX(i); s2[1] += nor.getY(i); s2[2] += nor.getZ(i);
      sums.set(k, s2);
    }
    const smooth = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      const [x, y, z] = sums.get(keys[i])!, len = Math.hypot(x, y, z) || 1;
      smooth[i * 3] = x / len; smooth[i * 3 + 1] = y / len; smooth[i * 3 + 2] = z / len;
    }
    out.setAttribute('normal', new THREE.BufferAttribute(smooth, 3));
  }
  hulls.set(geo, out);
  return out;
}

/** The ink of an outline `width` thick: the hull seen from inside, pushed out along its normals. */
export function inkHull(width: number, color = 0x1d2a3a): THREE.MeshBasicMaterial {
  const m = new THREE.MeshBasicMaterial({ color, side: THREE.BackSide });
  m.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>' + String.fromCharCode(10) + `transformed += normalize(normal) * ${width.toFixed(4)};`);
  };
  m.customProgramCacheKey = () => `ink${width}`;
  return m;
}

/** Give every (unskinned) mesh under `root` a toon material made from its own by `make` (called once per material
 *  name), a shadow, and an ink outline, except where `bare` says not (a face's eyes, brows and cheeks: painted on, an
 *  outline each made the face a scribble). Returns the meshes it toned. */
export function toonModel(root: THREE.Object3D, make: (name: string, own: THREE.Color) => THREE.MeshToonMaterial, ink: THREE.Material, bare: (mesh: THREE.Mesh) => boolean = () => false): THREE.Mesh[] {
  const made = new Map<string, THREE.MeshToonMaterial>();
  const meshes: THREE.Mesh[] = [];
  root.traverse((o) => { if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh); });
  const toon = (m: THREE.Material) => {
    if (!made.has(m.name)) made.set(m.name, make(m.name, ((m as THREE.MeshStandardMaterial).color || new THREE.Color(0xffffff)).clone()));
    return made.get(m.name)!;
  };
  for (const mesh of meshes) {
    mesh.castShadow = true;
    const noInk = bare(mesh);
    mesh.material = Array.isArray(mesh.material) ? mesh.material.map(toon) : toon(mesh.material);
    if (noInk) continue;
    const hull = new THREE.Mesh(hullOf(mesh.geometry), ink);
    hull.position.copy(mesh.position); hull.quaternion.copy(mesh.quaternion); hull.scale.copy(mesh.scale);
    hull.userData.ink = true;
    mesh.parent?.add(hull);
  }
  return meshes;
}
