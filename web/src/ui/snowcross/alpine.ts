import * as THREE from 'three';
import type { Course } from '../../core/minigames/snowcross/course';

type Put = (s: number, x: number, out: THREE.Vector3) => number;
const NAVY = 0x213953, GOLD = 0xffb52e, RED = 0xc33549, SNOW = 0xf4faff;

/** All fixed timber, signs and padded posts share one instanced draw per camera. */
export function alpineFurniture(course: Course, put: Put) {
  const blocks: THREE.Matrix4[] = [], colors: number[] = [];
  const pivot = new THREE.Object3D(), part = new THREE.Object3D();
  // Local +Z faces the approaching riders. Sink footings into the downhill side.
  function stand(s: number, x: number, turn = 0) {
    pivot.rotation.y = -put(s, x, pivot.position) + turn;
    pivot.updateMatrix();
  }
  function box(x: number, y: number, z: number, w: number, h: number, d: number, color: number, roll = 0) {
    part.position.set(x, y, z);
    part.rotation.z = roll;
    part.scale.set(w, h, d);
    part.updateMatrix();
    blocks.push(new THREE.Matrix4().multiplyMatrices(pivot.matrix, part.matrix));
    colors.push(color);
  }
  function lodge(s: number, x: number, tower: boolean) {
    stand(s, x, -Math.sign(x) * 0.78);
    const timber = 0x704644, beams = 0x443848;
    box(0, 0, 0, 6, 8, 4.6, timber);
    box(0, 3.95, 0, 4.23, 4.23, 4.58, timber, Math.PI / 4);
    for (const side of [-1, 1]) {
      const angle = -side * Math.PI / 4;
      box(side * 1.75, 5.35, 0, 5.15, .32, 5.6, beams, angle);
      box(side * 1.75, 5.62, 0, 5.35, .38, 5.8, SNOW, angle);
      box(side * 2.85, 1, 2.34, .24, 6.3, .18, beams);
    }
    for (const w of [-1.85, 0, 1.85]) {
      box(w, 2.7, 2.33, 1.32, 1.58, .11, beams);
      box(w, 2.7, 2.4, 1, 1.23, .07, 0xffce79);
      box(w, 2.7, 2.46, .1, 1.25, .07, beams);
      box(w, 2.83, 2.46, 1, .1, .07, beams);
      box(w, 2, 2.5, 1.46, .15, .3, SNOW);
    }
    box(0, 1.65, 2.36, 6.15, .34, .18, beams);
    box(0, 4.96, 2.36, 1.24, 1, .15, beams);
    box(0, 4.96, 2.48, .94, .69, .12, 0xffce79);
    box(0, 4.96, 2.57, .12, .82, .09, beams);
    for (const y of [2.3, 3.45]) box(0, y, 0, 6.08, .12, 4.68, beams);
    if (tower) {
      box(0, 7.8, -.8, 2.65, 5.2, 2.55, RED);
      box(0, 8.65, .51, 1.65, 1.65, .12, 0xffe8ad, Math.PI / 4);
      box(0, 8.95, .62, .13, .69, .13, NAVY);
      box(.2, 8.57, .62, .54, .13, .13, NAVY, -.45);
      box(0, 10.4, -.8, 3.3, .42, 3.25, SNOW);
      for (let tier = 0; tier < 5; tier++) {
        const w = 3.14 - tier * .58;
        box(0, 10.76 + tier * .39, -.8, w, .43, w, tier === 4 ? SNOW : NAVY);
      }
      box(0, 12.94, -.8, .24, 1, .24, GOLD);
      box(0, 13.44, -.8, .56, .56, .56, GOLD, Math.PI / 4);
    } else {
      box(1.8, 5.9, -.75, .8, 2.9, .78, RED);
      box(1.8, 7.4, -.75, 1, .26, 1, SNOW);
    }
  }
  lodge(15, -course.half - 6, false);
  const turns = course.pieces.flatMap((p, i) => p.curve ? [i] : []);
  for (const [n, i] of turns.entries()) {
    const piece = course.pieces[i], sign = -Math.sign(piece.curve);
    if (n % 2 === 0) lodge(course.starts[i] + piece.len * .79, sign * (course.half + 7), n === 2);
    for (let s = 2; s <= piece.len - 2; s += 8) {
      stand(course.starts[i] + s, sign * (course.half + 3.2));
      box(0, .82, 0, .15, 2.22, .15, NAVY);
      box(0, .48, 0, .42, 1.36, .42, RED);
      box(0, 1.13, 0, .43, .17, .43, SNOW);
      if (s % 24 === 10) {
        box(0, 2.06, 0, 1.55, 1.04, .15, NAVY);
        for (const y of [-1, 1]) box(0, 2.06 + y * .17, .1, .64, .18, .07, GOLD, y * sign * .62);
      }
    }
    // Fence panels are four metres wide, with a padded post every second panel.
    const last = 2 + Math.floor((piece.len - 4) / 4) * 4;
    if ((last - 2) % 8) {
      stand(course.starts[i] + last, sign * (course.half + 3.2));
      box(0, .78, 0, .24, 1.94, .24, RED);
    }
  }
  for (const side of [-1, 1]) {
    stand(1, side * (course.half * .55));
    box(0, 1, 0, .62, 2.5, .66, NAVY);
    box(0, 1.73, 0, .64, .58, .68, RED);
    box(0, 2.3, 0, .73, .2, .78, SNOW);
    stand(course.length, side * (course.half + .6));
    box(0, 3.275, 0, .8, 7.35, .8, NAVY);
    box(0, 1.15, 0, 1, 2.7, 1, RED);
    for (const y of [2.44, 6.72]) box(0, y, 0, 1.04, .24, 1.04, GOLD);
    box(0, 6.95, 0, 1.14, .3, 1.14, SNOW);
    for (const j of course.jumps) {
      stand(j.at, side * (course.half + 2.85));
      const size = j.kind === 'kicker' ? 3 : 2;
      box(0, 1.25, 0, 1.18, 2.8 + (size - 2), .32, NAVY);
      box(0, .4, 0, 1.22, .86, .36, GOLD);
      for (let k = 0; k < size; k++) for (const arm of [-1, 1]) {
        box(.21 * arm, 1.39 + k * .62, .18, .64, .2, .07, GOLD, -arm * .63);
      }
    }
  }
  const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(), new THREE.MeshLambertMaterial(), blocks.length);
  mesh.name = 'AlpineFurniture';
  blocks.forEach((m, i) => { mesh.setMatrixAt(i, m); mesh.setColorAt(i, new THREE.Color(colors[i])); });
  return mesh;
}

/** Diamond weave with a continuous top cable. Repeat once per four metres. */
export function raceNet() {
  const canvas = document.createElement('canvas');
  canvas.width = 256; canvas.height = 80;
  const ctx = canvas.getContext('2d')!;
  ctx.strokeStyle = '#ee6929'; ctx.lineWidth = 3;
  for (let x = -80; x <= 336; x += 20) {
    ctx.moveTo(x, 0); ctx.lineTo(x + 80, 80);
    ctx.moveTo(x, 0); ctx.lineTo(x - 80, 80);
  }
  ctx.stroke();
  ctx.fillStyle = '#ce3c32'; ctx.fillRect(0, 0, 256, 7); ctx.fillRect(0, 76, 256, 4);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  return new THREE.MeshBasicMaterial({ map, transparent: true, side: THREE.DoubleSide, depthWrite: false });
}
