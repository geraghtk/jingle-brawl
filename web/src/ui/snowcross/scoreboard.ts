import * as THREE from 'three';
import type { Rider } from '../../core/minigames/engines/slope';
import type { SnowcrossView } from '../../core/minigames/snowcross/view';
import { timeText } from './eventwords';
import { platePlaces } from './fx';

export function finishRows(view: SnowcrossView, riders: Rider[], names: readonly string[], colors: readonly string[]) {
  const e = view.event;
  const heat = e?.at ? e.rounds[e.at.round]?.heats[e.at.heat] : e?.rounds.at(-1)?.heats[0];
  const places = platePlaces(riders, view.stage !== 'gate' && view.stage !== 'board');
  return riders.flatMap((r, i) => {
    const line = heat?.lines?.find(l => l.id === view.order[i]);
    if (line?.dns) return [];
    const score = line?.ms != null ? timeText(line.ms) : r.done ? 'HOME' : line ? Math.round(line.m) + ' m' : '';
    return [{ place: line?.place ?? places[i], name: names[i] || 'Rider', color: colors[i], score }];
  }).sort((a, b) => a.place - b.place);
}

/** The board at the end of the run-out is shared by every camera. Redraw only when the order or result changes. */
export function finishBoard() {
  const canvas = document.createElement('canvas');
  canvas.width = 768; canvas.height = 384;
  const ctx = canvas.getContext('2d')!;
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const panel = new THREE.Mesh(new THREE.PlaneGeometry(18.4, 9.2), new THREE.MeshBasicMaterial({ map, toneMapped: false, fog: false }));
  panel.name = 'FinishScoreboard';
  let last = '';
  function update(rows: ReturnType<typeof finishRows>) {
    const key = JSON.stringify(rows);
    if (key === last) return;
    last = key;
    ctx.fillStyle = '#ffc443'; ctx.fillRect(0, 0, 768, 384);
    ctx.fillStyle = '#102445'; ctx.fillRect(9, 9, 750, 366);
    ctx.fillStyle = '#ffc443'; ctx.fillRect(12, 12, 744, 72);
    ctx.fillStyle = '#132745'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = '900 58px system-ui'; ctx.fillText('YuleDuel', 384, 45);
    const h = 282 / Math.max(2, rows.length);
    rows.forEach(({ place, color, name, score }, i) => {
      const y = 91 + h * i;
      ctx.fillStyle = i % 2 ? '#1f4163' : '#294f74'; ctx.fillRect(18, y, 732, h - 6);
      ctx.fillStyle = color; ctx.fillRect(18, y, 84, h - 6);
      ctx.fillStyle = '#102445'; ctx.textAlign = 'center';
      ctx.font = '900 ' + Math.min(72, h * .78) + 'px system-ui';
      ctx.fillText(place ? String(place) : '•', 60, y + h * .46);
      ctx.fillStyle = '#ffffff'; ctx.textAlign = 'left';
      ctx.fillText(name, 120, y + h * .46, score ? 385 : 600);
      ctx.fillStyle = '#ffdc79'; ctx.textAlign = 'right';
      ctx.fillText(score, 729, y + h * .46, 202);
    });
    map.needsUpdate = true;
  }
  return { panel, update };
}
