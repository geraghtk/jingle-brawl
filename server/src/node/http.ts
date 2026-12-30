// HTTP: make a room (the host), look at one (the join screen), join one (a phone), the built app,
// and (only with --debug-api, only from this machine) the test helpers' direct reads and writes.
import { inviteView } from '../../../web/src/core/invite';
import { waitingFor } from '../../../web/src/core/ahead';
import { verify } from '../auth/tokens';
import { config } from '../../../web/src/core/settings';
import type { GiftLinkReader } from '../link/gift';
import { timingSafeEqual } from 'node:crypto';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { networkInterfaces } from 'node:os';
import { promisify } from 'node:util';
import { brotliCompress, constants as zc, gzip } from 'node:zlib';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { getPath } from '../../../web/src/core/tx';
import { avatarOf } from '../../../web/src/core/avatars';
import type { JoinReq, LobbyRes } from '../../../web/src/net/protocol';
import { CUP_SIZE, humans } from '../../../web/src/core/minigames/cup';
import { ServerFull } from '../room/rooms';
import type { Rooms } from '../room/rooms';
import { Limiter, clientIp } from './limits';
import type { Kind, Limits } from './limits';
import { Metrics, silentLogger } from './log';
import type { Logger } from './log';
import { wsServer } from './ws';

export interface ServerOpts {
  rooms: Rooms; staticDir?: string | null; debugApi?: boolean;
  /** per-address limits (false = none: tests and dev, where everyone arrives through loopback) */
  limits?: Partial<Limits> | false;
  /** behind a reverse proxy: take the client's address from X-Forwarded-For */
  trustProxy?: boolean;
  log?: Logger;
  /** lets /metrics answer a caller that is not this machine: `Authorization: Bearer <token>` */
  metricsToken?: string;
  /** Reads a gift from a shop's page for a video-call night (link/gift.ts). Without one the route answers that it is off. */
  giftLinks?: GiftLinkReader;
  /** lets GET /api/feedback answer (the operator reads the contact page's messages): `Authorization: Bearer <token>`. Without one nobody can read them over HTTP. */
  feedbackToken?: string;
  /** The site's one address for search engines (JB_CANONICAL_HOST, e.g. `yuleduel.com`): a page asked for at
   *  `www.` that host is sent there for good, so the two addresses are not seen as two sites. */
  canonicalHost?: string;
}

const TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
  '.png': 'image/png', '.webp': 'image/webp', '.svg': 'image/svg+xml', '.ico': 'image/x-icon', '.jpg': 'image/jpeg', '.woff2': 'font/woff2',
  '.webmanifest': 'application/manifest+json', '.mp3': 'audio/mpeg', '.txt': 'text/plain; charset=utf-8', '.xml': 'application/xml; charset=utf-8',
  '.mp4': 'video/mp4',
};
/** Worth compressing: text. (Images and woff2 are compressed already.) */
const COMPRESSIBLE = new Set(['.html', '.css', '.js', '.json', '.svg', '.webmanifest', '.txt']);
const gzipAsync = promisify(gzip), brotliAsync = promisify(brotliCompress);
/** The static pages a path means: the front door, and the join link (also what an installed icon opens). */
const PAGE_FOR: Record<string, string[]> = { '/': ['index.html', 'player.html'], '/join': ['player.html'] };
/** Not for a browser's 404 page: the API, the socket, the test helpers, built files */
const NOT_A_PAGE = /^\/(api|ws|debug|assets)(\/|$)/;
const MAX_BODY = 64_000;

/** On every response. Room codes ride in page URLs, so no Referer leaves the site; framing only by
 *  our own pages (the host's phone shows the console in a tab);
 *  pages run only our own scripts, styles and fonts (drawings are data:/blob: images; a model's own
 *  textures are read from blob: addresses the page made itself, hence blob: in connect-src). */
function secure(req: IncomingMessage, res: ServerResponse) {
  const host = /^[A-Za-z0-9.:[\]-]+$/.test(req.headers.host || '') ? req.headers.host : null;
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('X-Frame-Options', 'SAMEORIGIN');
  res.setHeader('Content-Security-Policy', [
    "default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'",
    "font-src 'self'", "img-src 'self' data: blob:", "manifest-src 'self'",
    `connect-src 'self' blob:${host ? ` ws://${host} wss://${host}` : ''}`,
    "object-src 'none'", "base-uri 'none'", "form-action 'self'", "frame-ancestors 'self'", "frame-src 'self'",
  ].join('; '));
}

function json(res: ServerResponse, status: number, body: unknown, headers: Record<string, string> = {}) {
  res.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', ...headers });
  res.end(JSON.stringify(body ?? null));
}

/** A request body over MAX_BODY: answered, and its connection closed (the rest is never read). */
class TooBig extends Error {
  constructor() { super('too big'); }
}

async function body(req: IncomingMessage): Promise<unknown> {
  if (Number(req.headers['content-length']) > MAX_BODY) throw new TooBig();     // said so up front: not read at all
  const chunks = await new Promise<Buffer[]>((done, fail) => {
    let size = 0;
    const got: Buffer[] = [];
    const data = (c: Buffer) => {
      size += c.length;
      if (size <= MAX_BODY) { got.push(c); return; }
      req.off('data', data);
      req.pause();                    // (not destroyed here: the answer still has to go out on this socket)
      fail(new TooBig());
    };
    req.on('data', data);
    req.once('end', () => done(got));
    req.once('error', fail);
    req.once('aborted', () => fail(new Error('aborted')));
  });
  const s = Buffer.concat(chunks).toString('utf8');
  return s ? JSON.parse(s) : null;
}

/** This machine's IPv4 addresses on the local network (for the TV's join link). */
export const lanAddresses = () => Object.values(networkInterfaces()).flat()
  .filter((n) => n && n.family === 'IPv4' && !n.internal).map((n) => n!.address);

/** A browser's error report (POST /api/client-error): small, and only what helps find the bug. */
const clip = (v: unknown, n: number) => (typeof v === 'string' ? v.slice(0, n) : undefined);
export function clientError(b: unknown) {
  const r = (b && typeof b === 'object' ? b : {}) as Record<string, unknown>;
  const page = clip(r.page, 40);
  return { page: page && /^[a-z]+$/.test(page) ? page : 'unknown', message: clip(r.message, 500) || '(no message)',
    stack: clip(r.stack, 2000), build: clip(r.build, 40) };
}

export const FEEDBACK_KINDS = ['idea', 'bug', 'praise', 'other'] as const;
export const FEEDBACK_TEXT_MAX = 2000;
/** A contact-page message as sent (POST /api/feedback), checked: what to keep, or why not. `website` is a field
 *  no person sees; a robot that fills every field gives itself away, and is thanked and dropped. */
export function feedbackOf(b: unknown): { ok: true; drop?: boolean; kind: string; text: string; reply?: string } | { ok: false; error: string } {
  const r = (b && typeof b === 'object' && !Array.isArray(b) ? b : {}) as Record<string, unknown>;
  // (control characters out: the message is only ever shown as text, and this keeps it one tidy block)
  const tidy = (v: unknown) => (typeof v === 'string' ? v.replace(/[\u0000-\u0008\u000b-\u001f\u007f]/g, '').trim() : '');
  const text = tidy(r.text), reply = tidy(r.reply);
  const kind = (FEEDBACK_KINDS as readonly string[]).includes(r.kind as string) ? (r.kind as string) : 'other';
  if (!text) return { ok: false, error: 'Write a message first.' };
  if (text.length > FEEDBACK_TEXT_MAX) return { ok: false, error: `That is a long one. Keep it under ${FEEDBACK_TEXT_MAX} characters.` };
  if (reply && (reply.length > 120 || !/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(reply))) return { ok: false, error: 'That email address does not look right. Fix it, or leave it empty.' };
  return { ok: true, kind, text, ...(reply ? { reply } : {}), ...(tidy(r.website) ? { drop: true } : {}) };
}

/** Where a request is going, as a URL on this server. A path that starts with `//` would be read as
 *  another host's name (and may not parse at all): leading slashes count as one. Null: not a URL. */
function urlOf(req: IncomingMessage): URL | null {
  try { return new URL((req.url || '/').replace(/^\/{2,}/, '/'), 'http://x'); } catch { return null; }
}
const decoded = (path: string) => { try { return decodeURIComponent(path); } catch { return null; } };

/** Is this the secret? Compared in constant time, so the answer's timing says nothing about how much
 *  of a guess was right (a different length is simply wrong). */
export function sameSecret(given: unknown, secret: string): boolean {
  if (typeof given !== 'string') return false;
  const a = Buffer.from(given, 'utf8'), b = Buffer.from(secret, 'utf8');
  return a.length === b.length && timingSafeEqual(a, b);
}

const isLocal = (req: IncomingMessage) => ['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket.remoteAddress || '');
/** The name a request asked for is this machine's own (any port). A web page open in a browser on this
 *  machine can aim a name of its own at 127.0.0.1 (DNS rebinding); its requests still carry that name. */
const LOCAL_NAME = /^(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$/i;
const askedLocally = (req: IncomingMessage) => LOCAL_NAME.test(req.headers.host || '');

/** The debug API reads and writes any room, so it is for tests and dev on this machine only. Why a
 *  server asked to start with it must not start (null: it may). Behind a proxy every caller looks local. */
export function debugApiRefusal({ debugApi, trustProxy, nodeEnv }: { debugApi?: boolean; trustProxy?: boolean; nodeEnv?: string }): string | null {
  if (!debugApi) return null;
  if (trustProxy) return '--debug-api cannot be used with --trust-proxy (JB_TRUST_PROXY=1): behind a proxy every caller looks like this machine.';
  if (nodeEnv === 'production') return '--debug-api cannot be used with NODE_ENV=production: it lets anyone on this machine read and rewrite every room.';
  return null;
}

export function createAppServer({ rooms, staticDir, debugApi, limits, trustProxy = false, log = silentLogger, metricsToken, giftLinks, feedbackToken, canonicalHost }: ServerOpts) {
  const metrics = new Metrics();
  metrics.gauge('jb_rooms_live', () => rooms.size);
  metrics.gauge('jb_sockets_open', () => ws.size);
  const root = staticDir ? resolve(staticDir) : null;
  const limiter = limits === false ? null : new Limiter(limits || {}, () => rooms.clock.now());
  const ws = wsServer(rooms, { log, metrics, guard: { wait: (req) => (limiter ? limiter.missWait(clientIp(req, trustProxy)) : 0), miss: (req) => { if (limiter) limiter.take('miss', clientIp(req, trustProxy)); metrics.inc('jb_room_misses_total'); } } });
  /** ms to wait if this caller is over its `kind` limit, else 0 */
  const over = (kind: Kind, req: IncomingMessage) => {
    const wait = limiter ? limiter.take(kind, clientIp(req, trustProxy)) : 0;
    if (wait) metrics.inc('jb_rate_limited_total', { kind });
    return wait;
  };
  /** /metrics: this machine (not through a proxy, where everyone looks local), or the token */
  const mayReadMetrics = (req: IncomingMessage) =>
    (!trustProxy && isLocal(req)) || (!!metricsToken && sameSecret(req.headers.authorization, `Bearer ${metricsToken}`));
  /** /debug: only with --debug-api, never through a proxy, only from this machine, asked for by its own name */
  const mayDebug = (req: IncomingMessage) => !!debugApi && !trustProxy && isLocal(req) && askedLocally(req);
  /** Wrong room codes are counted per address, and an address that has used its allowance up is told to wait
   *  before it may ask about ANY room: a guesser cannot tell a real code from a wrong one while it waits. */
  const guessWait = (req: IncomingMessage) => {
    const wait = limiter ? limiter.missWait(clientIp(req, trustProxy)) : 0;
    if (wait) metrics.inc('jb_rate_limited_total', { kind: 'miss' });
    return wait;
  };
  const missed = (req: IncomingMessage) => { if (limiter) limiter.take('miss', clientIp(req, trustProxy)); metrics.inc('jb_room_misses_total'); };
  const tooMany = (res: ServerResponse, wait: number) =>
    json(res, 429, { error: 'Too many tries. Please wait a moment and try again.' }, { 'Retry-After': String(Math.ceil(wait / 1000)) });

  /** A compressed copy of a file, made once per version of it (path + mtime + size) */
  const packed = new Map<string, Promise<{ gzip: Buffer; br: Buffer }>>();
  const pack = (file: string, st: { mtimeMs: number; size: number }) => {
    const key = `${file}|${st.mtimeMs}|${st.size}`;
    let p = packed.get(key);
    if (!p) {
      if (packed.size > 200) packed.clear();
      p = readFile(file).then(async (raw) => ({
        gzip: await gzipAsync(raw, { level: 9 }),
        br: await brotliAsync(raw, { params: { [zc.BROTLI_PARAM_QUALITY]: 9, [zc.BROTLI_PARAM_SIZE_HINT]: raw.length } }),
      }));
      p.catch(() => packed.delete(key));
      packed.set(key, p);
    }
    return p;
  };
  /** Static file: hashed build files cached for good, fonts/v1 too, icons a day, the rest revalidated */
  async function sendFile(req: IncomingMessage, res: ServerResponse, file: string, status: number) {
    const ext = extname(file).toLowerCase();
    const rel = file.slice(root!.length).split(sep).join('/');
    const forever = rel.startsWith('/assets/') || /^\/fonts\/v\d+\//.test(rel);
    const headers: Record<string, string> = {
      'Content-Type': TYPES[ext] || 'application/octet-stream',
      'Cache-Control': status !== 200 ? 'no-cache' : forever ? 'public, max-age=31536000, immutable' : rel.startsWith('/icons/') ? 'public, max-age=86400' : 'no-cache',
    };
    const st = statSync(file);
    if (COMPRESSIBLE.has(ext)) {
      headers.Vary = 'Accept-Encoding';
      const accept = String(req.headers['accept-encoding'] || '');
      const tokens = accept.split(/[\s,;]+/);
      const enc = tokens.includes('br') ? 'br' : tokens.includes('gzip') ? 'gzip' : null;
      if (enc) {
        const body = (await pack(file, st))[enc];
        res.writeHead(status, { ...headers, 'Content-Encoding': enc, 'Content-Length': String(body.length) });
        return res.end(req.method === 'HEAD' ? undefined : body);
      }
    }
    // a part of a file (`Range: bytes=a-b`): a phone will not play a film it cannot ask for in pieces
    headers['Accept-Ranges'] = 'bytes';
    const range = status === 200 ? /^bytes=(\d*)-(\d*)$/.exec(String(req.headers.range || '')) : null;
    if (range && (range[1] || range[2])) {
      const start = range[1] ? Number(range[1]) : Math.max(0, st.size - Number(range[2]));
      const end = range[1] && range[2] ? Math.min(Number(range[2]), st.size - 1) : st.size - 1;
      if (start >= st.size || start > end) { res.writeHead(416, { ...headers, 'Content-Range': `bytes */${st.size}`, 'Content-Length': '0' }); return res.end(); }
      res.writeHead(206, { ...headers, 'Content-Range': `bytes ${start}-${end}/${st.size}`, 'Content-Length': String(end - start + 1) });
      if (req.method === 'HEAD') return res.end();
      return void createReadStream(file, { start, end }).pipe(res);
    }
    res.writeHead(status, { ...headers, 'Content-Length': String(st.size) });
    if (req.method === 'HEAD') return res.end();
    createReadStream(file).pipe(res);
  }

  const server = createServer(async (req, res) => {
    try {
      secure(req, res);
      const url = urlOf(req);
      if (!url) return json(res, 404, { error: 'not found' });
      const parts = url.pathname.split('/').filter(Boolean);

      if (url.pathname === '/healthz') return json(res, 200, { ok: true, now: rooms.clock.now() });
      // one address for the site: www.<host> goes to <host> for good (pages only: the API and sockets answer where they are asked)
      if (canonicalHost && (req.method === 'GET' || req.method === 'HEAD') && !url.pathname.startsWith('/api/')
        && String(req.headers.host || '').toLowerCase().split(':')[0] === `www.${canonicalHost}`) {
        res.writeHead(301, { Location: `https://${canonicalHost}${url.pathname}${url.search}`, 'Cache-Control': 'public, max-age=3600' });
        return res.end();
      }
      // the TV's Wi-Fi join link; behind a proxy the page's own address is the link
      // and the critics this server offers beyond the fixed list (the operator's own endpoint: its name and whether it is
      // this machine, never its address)
      if (url.pathname === '/api/info') {
        const { custom } = rooms.criticOffer();
        // the local critic runs on the PC running the game: a server behind a proxy (the public site) is nobody's PC, so it is not offered there
        const critics = { ...(custom ? { custom } : {}), ...(trustProxy ? {} : { local: true as const }) };
        return json(res, 200, { ips: trustProxy ? [] : lanAddresses(), ...(Object.keys(critics).length ? { critics } : {}) });
      }
      if (url.pathname === '/metrics') {
        if (!mayReadMetrics(req)) return json(res, 404, { error: 'not found' });
        res.writeHead(200, { 'Content-Type': 'text/plain; version=0.0.4', 'Cache-Control': 'no-store' });
        return res.end(metrics.render());
      }
      if (url.pathname === '/api/client-error' && req.method === 'POST') {
        const wait = over('report', req);
        if (wait) return tooMany(res, wait);
        const e = clientError(await body(req));
        metrics.inc('jb_client_errors_total', { page: e.page });
        log.warn('client.error', e);
        res.writeHead(204);
        return res.end();
      }

      // The contact page's form. The message is kept in the store and never logged; the operator reads the inbox
      // with the token (no token set: nobody reads it over HTTP, and the address looks like any missing page).
      if (url.pathname === '/api/feedback' && req.method === 'POST') {
        const wait = over('feedback', req);
        if (wait) return tooMany(res, wait);
        const f = feedbackOf(await body(req));
        if (!f.ok) return json(res, 400, { error: f.error });
        if (!f.drop && !rooms.store.addFeedback({ at: rooms.clock.now(), kind: f.kind, text: f.text, ...(f.reply ? { reply: f.reply } : {}) })) {
          metrics.inc('jb_feedback_total', { result: 'full' });
          return json(res, 503, { error: 'The inbox is full right now. Please email instead.' });
        }
        metrics.inc('jb_feedback_total', { result: f.drop ? 'dropped' : 'kept' });
        return json(res, 200, { ok: true });
      }
      if (url.pathname === '/api/feedback' && req.method === 'GET') {
        if (!feedbackToken || !sameSecret(req.headers.authorization, `Bearer ${feedbackToken}`)) return json(res, 404, { error: 'not found' });
        return json(res, 200, { messages: rooms.store.feedback(Math.min(1000, Math.max(1, Number(url.searchParams.get('limit')) || 200))) });
      }

      // Setup checks an AI critic key where it is typed. The key is passed to the provider once and kept nowhere:
      // never logged, never in a metric's label; the answer carries no part of it (critic.ts: scrub)
      if (url.pathname === '/api/critic-check' && req.method === 'POST') {
        const wait = over('critic', req);
        if (wait) return tooMany(res, wait);
        const b = ((await body(req)) || {}) as { backend?: unknown; key?: unknown };
        const out = await rooms.checkCriticKey(b.backend, b.key);
        metrics.inc('jb_critic_checks_total', { result: out.ok ? 'ok' : out.refused ? 'refused' : 'failed' });
        return json(res, 200, out);
      }

      // the same for the key of the voice that reads the critic's review out (critic/voice.ts)
      if (url.pathname === '/api/voice-check' && req.method === 'POST') {
        const wait = over('critic', req);
        if (wait) return tooMany(res, wait);
        const b = ((await body(req)) || {}) as { voice?: unknown; key?: unknown };
        return json(res, 200, await rooms.checkVoiceKey(b.voice, b.key));
      }

      if (parts[0] === 'api' && parts[1] === 'rooms') {
        if (parts.length === 2 && req.method === 'POST') {
          const wait = over('create', req);
          if (wait) return tooMany(res, wait);
          const b = (await body(req)) as { settings?: unknown; practice?: boolean; cup?: boolean } | null;
          const settings = b?.settings && typeof b.settings === 'object' && !Array.isArray(b.settings) ? b.settings : {};
          const made = rooms.create(settings as Record<string, unknown>, b?.practice === true || b?.cup === true, b?.cup === true);
          metrics.inc('jb_rooms_created_total');
          log.info('room.created', { room: made.code });
          return json(res, 200, b?.practice === true || b?.cup === true ? { code: made.code } : made);
        }
        const room = parts[2] ? rooms.get(parts[2]) : null;
        if (parts[3] === 'lobby' && req.method === 'GET') {
          const wait = over('lobby', req);
          if (wait) return tooMany(res, wait);
          const hold = guessWait(req);
          if (hold) return tooMany(res, hold);
          if (!room) { missed(req); return json(res, 200, { exists: false } satisfies LobbyRes); }
          const g = room.state.game;
          return json(res, 200, {
            exists: true, phase: g.phase, ...(g.cup ? { cup: true } : {}),
            avatars: Object.values(g.players || {}).map((p) => avatarOf(p.name, p.avatar).id),
            ...(waitingFor(g) != null ? { playOn: waitingFor(g)!, invite: inviteView(g) } : {}),
          } satisfies LobbyRes);
        }
        if ((parts[3] === 'join' || parts[3] === 'pair') && req.method === 'POST') {
          const wait = over('join', req);
          if (wait) return tooMany(res, wait);
          const hold = guessWait(req);
          if (hold) return tooMany(res, hold);
          if (!room) { missed(req); return json(res, 404, { error: 'Game not found! Check the room code.' }); }
          const reqBody = await body(req);
          const pairing = parts[3] === 'pair';
          if (pairing !== !!room.state.game.settings?.practiceOnly) {
            missed(req);
            return json(res, 404, { error: pairing ? 'No practice session with that code.' : 'Use Try a Duel to join this practice session.' });
          }
          const cup = room.state.game.cup;
          if (cup && (cup.phase !== 'lobby' || humans(room.state.game).length >= CUP_SIZE)) return json(res, 409, { error: 'This cup has started or is full.' });
          if (pairing && !cup && Object.values(room.state.game.players || {}).some((p) => !p.isBot)) {
            return json(res, 409, { error: 'A controller is already paired. Choose Try a Duel on the shared screen for a new code.' });
          }
          const out = room.join(pairing ? { name: cup ? (reqBody as JoinReq)?.name || 'Player ' + (humans(room.state.game).length + 1) : 'Challenger' } : (reqBody || {}) as JoinReq);
          if ('taken' in out) return json(res, 409, out);   // (a name already in the lobby: the phone asks "is that you?" and sends again)
          if ('error' in out) return json(res, 400, out);
          metrics.inc('jb_joins_total');
          return json(res, 200, { pid: out.pid, token: rooms.token({ room: room.code, born: room.born, role: 'player', pid: out.pid }), ...(out.waiting ? { waiting: true } : {}) });
        }
        // the review, read out: only the shared screen and the console are told its id, which cannot be guessed
        if (parts[3] === 'review' && req.method === 'GET') {
          const sound = room?.reviewSound(parts[4] || '');
          if (!sound) return json(res, 404, { error: 'not found' });
          res.writeHead(200, { 'Content-Type': sound.type, 'Content-Length': sound.audio.length, 'Cache-Control': 'no-store' });
          return res.end(sound.audio);
        }
        // a player on a video-call night pastes a shop link for their gift: the server reads the page for them (and
        // only for them: a seat in this room, in its lobby). The link is not kept or logged; what comes back goes
        // to that phone to check and change before anything is entered
        if (parts[3] === 'gift-link' && req.method === 'POST') {
          const wait = over('link', req);
          if (wait) return tooMany(res, wait);
          const b = ((await body(req)) || {}) as { token?: unknown; url?: unknown };
          const c = typeof b.token === 'string' ? verify(rooms.secret, b.token) : null;
          if (!room || !c || c.role !== 'player' || c.room !== room.code || c.born !== room.born || !room.hasPlayer(c.pid)) return json(res, 403, { ok: false, error: 'Only a player in this game can do that' });
          const g = room.state.game;
          if (g.phase !== 'lobby' || !config(g.settings).giftsAhead) return json(res, 200, { ok: false, error: 'Gifts are not being entered now' });
          if (!giftLinks) return json(res, 200, { ok: false, error: 'Links cannot be read on this server' });
          const out = typeof b.url === 'string' && b.url.trim() ? await giftLinks(b.url.slice(0, 2000)) : { ok: false as const, error: 'Paste a link first' };
          metrics.inc('jb_gift_links_total', { result: out.ok ? 'read' : 'refused' });
          return json(res, 200, out);
        }
        return json(res, 404, { error: 'not found' });
      }

      if (parts[0] === 'debug') {
        if (!mayDebug(req)) return json(res, 404, { error: 'not found' });
        const room = parts[1] === 'rooms' && parts[2] ? rooms.get(parts[2]) : null;
        if (!room) return json(res, 200, null);                     // like the database: a missing room reads as null
        const path = parts.slice(3).join('/');
        if (req.method === 'GET') return json(res, 200, path ? getPath(room.state.game, path) ?? null : room.state.game);
        if (req.method === 'POST' && path === 'reload') { rooms.evict(room.code); rooms.get(room.code); return json(res, 200, { ok: true }); }
        if (req.method === 'PUT' && path) { room.debugWrite({ [path]: await body(req) }); return json(res, 200, { ok: true }); }
        if (req.method === 'PATCH' && !path) { room.debugWrite(((await body(req)) || {}) as Record<string, unknown>); return json(res, 200, { ok: true }); }
        return json(res, 405, { error: 'method' });
      }

      if (root && (req.method === 'GET' || req.method === 'HEAD')) {
        const path = decoded(url.pathname);
        const names = path == null ? [] : PAGE_FOR[path] || [path];
        for (const name of names) {
          const file = normalize(join(root, name));
          if ((file + sep).startsWith(root + sep) && existsSync(file) && statSync(file).isFile()) return sendFile(req, res, file, 200);
        }
        // a browser asking for a page that is not here gets a page; everything else the JSON below
        if (path != null && !NOT_A_PAGE.test(path) && /text\/html/.test(String(req.headers.accept || ''))) {
          const missing = join(root, '404.html');
          if (existsSync(missing)) return sendFile(req, res, missing, 404);
        }
      }
      json(res, 404, { error: 'not found' });
    } catch (e) {
      if (e instanceof ServerFull) {
        metrics.inc('jb_rooms_refused_total');
        log.warn('rooms.full', { live: rooms.size });
        return json(res, 503, { error: e.message }, { 'Retry-After': '300' });
      }
      // the rest of an oversized body is not read: this connection ends with the answer, so the
      // unread bytes are never taken for the caller's next request
      if (e instanceof TooBig) res.setHeader('Connection', 'close');
      log.warn('http.error', { path: (req.url || '').split('?')[0].slice(0, 100), error: (e as Error).message.slice(0, 200) });
      json(res, 400, { error: (e as Error).message.slice(0, 200) });
    }
  });

  server.on('upgrade', (req, socket, head) => {
    // (an error thrown here is uncaught: it would stop the server)
    if (urlOf(req)?.pathname !== '/ws') return socket.destroy();
    if (limiter) {
      const ip = clientIp(req, trustProxy);
      if (limiter.take('connect', ip) || !limiter.openSocket(ip)) {
        metrics.inc('jb_rate_limited_total', { kind: 'socket' });
        socket.end('HTTP/1.1 429 Too Many Requests\r\nRetry-After: 10\r\nContent-Length: 0\r\n\r\n');
        return;
      }
      socket.once('close', () => limiter.closeSocket(ip));
    }
    ws.upgrade(req, socket, head);
  });

  return {
    server, metrics,
    close() { ws.close(); server.close(); },
  };
}
