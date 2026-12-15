// node tools/shots/mecha-review.mjs <output> <candidate.glb> [...] against npm run dev.
// One local practice room, one course. Substitute each candidate only in its own spectator tab.
import { chromium } from '@playwright/test';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, basename, dirname } from 'node:path';
import { createRequire } from 'node:module';

const [out, ...models] = process.argv.slice(2);
if (!models.length) throw new Error('Give an output directory and at least one GLB');
const labels = models.map(file => basename(file, '.glb'));
if (labels.some(name => !name || name === '.' || name === '..') ||
    new Set(labels.map(name => name.toLowerCase())).size !== models.length) {
  throw new Error('Give each GLB a distinct filename for its captures');
}
const manifest = [];
const rows = [];
const png = path => 'data:image/png;base64,' + readFileSync(path).toString('base64');
process.env.BASE_URL = process.env.PLAYER_BASE = 'http://localhost:5173';
process.env.DEBUG_BASE = 'http://127.0.0.1:8787';
const H = createRequire(import.meta.url)('../../e2e/helpers.js');
const browser = await chromium.launch();
try {
  const { host, roomCode } = await H.createGame(browser);
  await H.joinPlayers(browser, roomCode, ['Alex', 'Blair', 'Cam', 'Drew']);
  await H.labStart(host, 'mecha_santa');
  const a = await H.arena(roomCode);
  const teams = a.state.teams;
  const obstacle = kind => a.state.course.obstacles.find(o => o.kind === kind);
  let version = a.stateVersion;
  const stage = async (left, right) => {
    const next = teams.map((t, i) => {
      const walker = { ...t.walker, ...(i ? right : left) };
      // Advancing past a wall in a real race leaves it cleared on this track.
      walker.hits = { ...walker.hits };
      for (const o of a.state.course.obstacles) {
        if (o.kind === 'wall' && o.at < walker.pos) walker.hits[o.id] = t.walk.wallHits;
      }
      return { ...t, walker };
    });
    await H.dbPatch(roomCode, { 'arena/state/teams': next, 'arena/stateVersion': version += 100 });
  };
  for (const file of models) {
    const dir = join(out, basename(file, '.glb'));
    mkdirSync(dir, { recursive: true });
    const data = readFileSync(file);
    const json = JSON.parse(data.subarray(20, 20 + data.readUInt32LE(12)).toString());
    for (const key of ['head','aerial','smile','brow0','brow1','key','flame','arm0','arm1','leg0','leg1']) {
      if (!json.nodes.some(node => node.name === key)) throw new Error(file + ' missing ' + key);
    }
    await stage({ pos: 0 }, { pos: 7 });
    const tv = await browser.newPage({ viewport: { width: 960, height: 540 } });
    const errors = [];
    tv.on('request', request => {
      if (request.url().endsWith('/art/mecha/mecha_santa.glb')) errors.push('Unexpected Clockwork fallback');
    });
    tv.on('pageerror', e => errors.push(e.message));
    const pattern = '**/art/mecha/workshop-loader.glb';
    await tv.route(pattern, route => route.fulfill({ body: data, contentType: 'model/gltf-binary' }));
    const loaded = tv.waitForResponse(pattern);
    await tv.goto(H.BASE + '/tv.html?room=' + roomCode);
    await (await loaded).finished();
    await tv.locator('.ms-canvas').waitFor();
    const shoot = async (name, wait) => {
      await tv.waitForTimeout(wait);
      await tv.screenshot({ path: join(dir, name + '.png') });
    };
    await shoot('stand', 1400);
    const move = (kind, from, to, at = Date.now() + 250) => ({ pos: from, move: { kind, leg: 1, from, to, at, lands: at + 1000 } });
    await stage(move('step', 0, 2), move('jump', 5, 9));
    for (let i = 0; i < 12; i++) await shoot('move-' + String(i).padStart(2, '0'), 115);
    for (const kind of ['wall','climb','rope','ice']) {
      const o = obstacle(kind);
      // A fixed seven-unit offset can put the other team inside a chimney or over a gap.
      const pos = [7, 6, 5, 4, 8, 9, 3].map(d => o.at - d).find(x =>
        a.state.course.obstacles.every(p => {
          if (p.kind === 'climb') return x <= p.at || x >= p.at + teams[0].walk.vault;
          if (p.kind === 'gap' || p.kind === 'rope') return x <= p.at || x >= p.at + p.width;
          return true;
        }));
      if (pos === undefined) throw new Error('No clear position before ' + o.id);
      const grip = kind === 'climb' || kind === 'rope' ? { id: o.id, kind, rung: 1, at: Date.now() } : undefined;
      await stage({ pos }, { pos: o.at, grip });
      await shoot(kind, 1550);
      if (kind === 'wall') {
        const hit = { kind: 'hit', at: Date.now(), id: o.id, n: 1 };
        await stage({ pos }, { pos: o.at, hits: { [o.id]: 1 }, events: [hit] });
        for (let i = 0; i < 5; i++) await shoot('wall-hit-' + i, 70);
      }
    }
    await stage({ pos: 1 }, move('boost', 6, 9));
    await shoot('boost', 770);
    await stage({ pos: 1 }, { pos: a.state.course.length - 1 });
    await shoot('split', 1500);
    if (errors.length || await tv.locator('.ms-nogl').count()) throw new Error('Scene failed ' + errors.join(', '));
    await tv.close();
    const name = basename(file, '.glb');
    const triangles = json.meshes.flatMap(m => m.primitives).reduce((sum, p) =>
      sum + json.accessors[p.indices ?? p.attributes.POSITION].count / 3, 0);
    manifest.push({ name, bytes: data.length, triangles, sha256: createHash('sha256').update(data).digest('hex') });
    const renders = ['race', 'green_race'].map(pose => join(dirname(file), name, pose + '.png'));
    rows.push({ name, images: [...(renders.every(path => existsSync(path)) ? renders : []), join(dir, 'stand.png')].map(png) });
    console.log('Captured', dir);
  }
  writeFileSync(join(out, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  const page = await browser.newPage({ viewport: { width: 960, height: 70 + rows.length * 350 } });
  await page.evaluate(async rows => {
    const canvas = document.createElement('canvas');
    document.body.style.margin = '0';
    document.body.append(canvas);
    canvas.width = innerWidth;
    canvas.height = innerHeight;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#101c37';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = 'bold 26px Arial';
    ctx.fillStyle = '#fff6e5';
    ctx.fillText('YuleDuel   /   Mecha Santa V3', 24, 42);
    for (const [i, row] of rows.entries()) {
      const y = 102 + i * 350;
      ctx.font = 'bold 19px Arial';
      ctx.fillStyle = '#ffd575';
      ctx.fillText(row.name[0].toUpperCase() + row.name.slice(1), 24, y - 12);
      let x = 24;
      for (const src of row.images) {
        const image = new Image();
        image.src = src;
        await image.decode();
        const w = Math.min(512, 288 * image.width / image.height);
        ctx.drawImage(image, x, y, w, 288);
        x += w + 8;
      }
    }
  }, rows);
  await page.screenshot({ path: join(out, 'lineup.png') });
} finally {
  await browser.close();
}
