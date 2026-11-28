// What the server serves besides the API: the front door, the join link, a page for a wrong address,
// compression and cache headers. A temp folder stands in for dist/.
import { afterEach, describe, expect, it } from 'vitest';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { request } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { brotliDecompressSync, gunzipSync } from 'node:zlib';
import { Rooms } from '../room/rooms';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { createAppServer } from './http';

let close: (() => void) | null = null;
const dirs: string[] = [];
afterEach(() => { close?.(); close = null; for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true }); });

const BIG = '<!doctype html><title>x</title>' + '<p>hello hello hello</p>'.repeat(200);
function site(files: Record<string, string | Buffer>) {
  const dir = mkdtempSync(join(tmpdir(), 'jb-site-')); dirs.push(dir);
  for (const [name, data] of Object.entries(files)) {
    mkdirSync(join(dir, name, '..'), { recursive: true });
    writeFileSync(join(dir, name), data);
  }
  return dir;
}
async function boot(staticDir: string) {
  const rooms = new Rooms(new MemoryStore(), new FakeClock(), { secret: 'test' });
  const app = createAppServer({ rooms, staticDir, debugApi: false });
  await new Promise<void>((r) => app.server.listen(0, '127.0.0.1', () => r()));
  close = () => { app.close(); rooms.close(); };
  return (app.server.address() as AddressInfo).port;
}
/** Raw bytes, headers as written (fetch would decompress and add its own Accept-Encoding) */
function get(port: number, path: string, headers: Record<string, string> = {}, method = 'GET') {
  return new Promise<{ status: number; headers: Record<string, string | string[] | undefined>; body: Buffer }>((resolve, reject) => {
    const req = request({ host: '127.0.0.1', port, path, method, headers }, (res) => {
      const chunks: Buffer[] = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode || 0, headers: res.headers, body: Buffer.concat(chunks) }));
    });
    req.on('error', reject);
    req.end();
  });
}
const text = (r: { body: Buffer }) => r.body.toString('utf8');

describe('static routes', () => {
  it('/ is index.html when there is one, else the player page; /join is always the player page', async () => {
    const both = await boot(site({ 'index.html': 'HOME', 'player.html': 'PLAYER' }));
    expect(text(await get(both, '/'))).toBe('HOME');
    expect(text(await get(both, '/join'))).toBe('PLAYER');
    expect(text(await get(both, '/join?room=ABCD'))).toBe('PLAYER');
    expect(text(await get(both, '/player.html?room=ABCD'))).toBe('PLAYER');
    close!();
    const only = await boot(site({ 'player.html': 'PLAYER' }));
    expect(text(await get(only, '/'))).toBe('PLAYER');
  });

  it('a browser at an unknown path gets 404.html with a 404; the API and the rest keep the JSON 404', async () => {
    const port = await boot(site({ 'player.html': 'P', '404.html': 'LOST', 'assets/a.js': '//' }));
    const nav = { Accept: 'text/html,application/xhtml+xml,*/*;q=0.8' };
    const page = await get(port, '/nope', nav);
    expect([page.status, text(page), page.headers['content-type']]).toEqual([404, 'LOST', 'text/html; charset=utf-8']);
    expect(page.headers['content-security-policy']).toContain("default-src 'self'");
    expect(text(await get(port, '/a/b/c', nav))).toBe('LOST');
    for (const path of ['/api/nope', '/api/rooms/ZZZZ/nope', '/debug/x', '/ws', '/assets/missing.js', '/assets/']) {
      const r = await get(port, path, nav);
      expect([path, r.status, r.headers['content-type']]).toEqual([path, 404, 'application/json']);
    }
    const fetchish = await get(port, '/nope', { Accept: '*/*' });      // a script's fetch: not a navigation
    expect([fetchish.status, fetchish.headers['content-type']]).toEqual([404, 'application/json']);
    const head = await get(port, '/nope', nav, 'HEAD');
    expect([head.status, head.body.length]).toEqual([404, 0]);
  });

  it('without a 404.html, a browser still gets the JSON 404', async () => {
    const port = await boot(site({ 'player.html': 'P' }));
    expect((await get(port, '/nope', { Accept: 'text/html' })).headers['content-type']).toBe('application/json');
  });

  it('robots.txt and the manifest have their own types', async () => {
    const port = await boot(site({ 'robots.txt': 'User-agent: *', 'manifest.webmanifest': '{}' }));
    expect((await get(port, '/robots.txt')).headers['content-type']).toBe('text/plain; charset=utf-8');
    expect((await get(port, '/manifest.webmanifest')).headers['content-type']).toBe('application/manifest+json');
  });
});

describe('static compression and caching', () => {
  const dir = () => site({
    'player.html': BIG, 'style.css': 'a{b:c}'.repeat(300), 'logo.png': Buffer.from(BIG), 'fonts/v1/f.woff2': Buffer.from(BIG),
    'fonts/fonts.css': 'x', 'icons/i.png': 'png', 'assets/app-1.js': 'js'.repeat(500),
  });

  it('gzip decodes to the file, brotli too (and is preferred), with Vary', async () => {
    const port = await boot(dir());
    const gz = await get(port, '/player.html', { 'Accept-Encoding': 'gzip, deflate' });
    expect(gz.headers['content-encoding']).toBe('gzip');
    expect(gz.headers.vary).toBe('Accept-Encoding');
    expect(gz.headers['content-length']).toBe(String(gz.body.length));
    expect(gz.body.length).toBeLessThan(BIG.length / 4);
    expect(gunzipSync(gz.body).toString()).toBe(BIG);
    const br = await get(port, '/style.css', { 'Accept-Encoding': 'gzip, br' });
    expect(br.headers['content-encoding']).toBe('br');
    expect(brotliDecompressSync(br.body).toString()).toBe('a{b:c}'.repeat(300));
    expect(br.headers['content-type']).toBe('text/css');
    const again = await get(port, '/player.html', { 'Accept-Encoding': 'gzip' });      // from the cache
    expect(gunzipSync(again.body).toString()).toBe(BIG);
    const head = await get(port, '/player.html', { 'Accept-Encoding': 'gzip' }, 'HEAD');
    expect([head.headers['content-encoding'], head.body.length]).toEqual(['gzip', 0]);
  });

  it('without Accept-Encoding the file comes as it is; images and fonts are never compressed', async () => {
    const port = await boot(dir());
    const plain = await get(port, '/player.html');
    expect(plain.headers['content-encoding']).toBeUndefined();
    expect(plain.headers.vary).toBe('Accept-Encoding');
    expect(text(plain)).toBe(BIG);
    for (const path of ['/logo.png', '/fonts/v1/f.woff2']) {
      const r = await get(port, path, { 'Accept-Encoding': 'gzip, br' });
      expect([path, r.headers['content-encoding']]).toEqual([path, undefined]);
      expect(text(r)).toBe(BIG);
    }
  });

  it('a changed file is served as it now is, not from the cache', async () => {
    const d = dir();
    const port = await boot(d);
    await get(port, '/style.css', { 'Accept-Encoding': 'gzip' });
    writeFileSync(join(d, 'style.css'), 'z{y:x}');
    expect(gunzipSync((await get(port, '/style.css', { 'Accept-Encoding': 'gzip' })).body).toString()).toBe('z{y:x}');
  });

  it('cache headers: built assets and versioned fonts for a year, icons a day, the rest revalidated', async () => {
    const port = await boot(dir());
    const cc = async (p: string) => (await get(port, p)).headers['cache-control'];
    expect(await cc('/assets/app-1.js')).toBe('public, max-age=31536000, immutable');
    expect(await cc('/fonts/v1/f.woff2')).toBe('public, max-age=31536000, immutable');
    expect(await cc('/fonts/fonts.css')).toBe('no-cache');
    expect(await cc('/icons/i.png')).toBe('public, max-age=86400');
    expect(await cc('/player.html')).toBe('no-cache');
    expect((await get(port, '/fonts/v1/f.woff2')).headers['content-type']).toBe('font/woff2');
  });
});
