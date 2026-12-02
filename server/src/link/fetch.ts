// Fetching a web address somebody typed, safely. The room server does this in one place only: reading a gift from
// a shop's page (gift.ts). Everything a stranger could use to make this server call something it should not is
// shut here:
//   - https only, the default port only, no user name or password in the address;
//   - the name must resolve to public addresses only (no loopback, private networks, link-local, carrier-grade
//     NAT, multicast, or their IPv6 forms), and the request is made to the very address that was checked (the
//     name is not looked up a second time, so it cannot change between the check and the call);
//   - a redirect is followed by hand, each hop checked the same way, and only a few of them;
//   - the reply is read up to a size limit and no further, within a time limit, and only if it is the kind asked for;
//   - nothing of the player goes with the request: no cookies, no referrer, a plain browser-like agent line.
import { lookup as dnsLookup } from 'node:dns/promises';
import { request as httpsRequest } from 'node:https';
import { request as httpRequest } from 'node:http';
import { isIP } from 'node:net';

export interface Fetched { status: number; type: string; body: Buffer; url: string }
export interface FetchDeps {
  /** Name to addresses (tests give their own). */
  resolve?: (host: string) => Promise<string[]>;
  /** Tests only: plain http to this machine, so a test server can stand in for a shop. Never set in the server. */
  insecure?: boolean;
}
export interface FetchLimits {
  maxBytes: number; timeoutMs: number; accept: RegExp; maxHops?: number;
  /** A reply longer than `maxBytes` is cut there and kept (a page says what it is near its top), not refused. */
  truncate?: boolean;
  /** How long to wait for the site to start answering (default 6 s), within `timeoutMs` for the whole reply. */
  answerMs?: number;
}

/** Why an address is refused, in words a player can read. */
export class LinkRefused extends Error {}

const v4 = (ip: string) => ip.split('.').map(Number);
/** Is this an address on the public internet (anything else is ours or somebody's private network)? */
export function isPublicAddress(ip: string): boolean {
  const kind = isIP(ip);
  if (kind === 4) {
    const [a, b, c] = v4(ip);
    if (a === 0 || a === 10 || a === 127) return false;
    if (a === 100 && b >= 64 && b <= 127) return false;             // carrier-grade NAT
    if (a === 169 && b === 254) return false;                       // link-local (and cloud metadata)
    if (a === 172 && b >= 16 && b <= 31) return false;
    if (a === 192 && b === 168) return false;
    if (a === 192 && b === 0 && (c === 0 || c === 2)) return false; // protocol assignments, documentation
    if (a === 198 && (b === 18 || b === 19)) return false;          // benchmarking
    if (a === 198 && b === 51 && c === 100) return false;
    if (a === 203 && b === 0 && c === 113) return false;
    return a < 224;                                                 // not multicast, reserved or broadcast
  }
  if (kind === 6) {
    const x = ip.toLowerCase();
    const mapped = /^::ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(x);
    if (mapped) return isPublicAddress(mapped[1]);
    if (x === '::' || x === '::1' || x.startsWith('::ffff:')) return false;
    const first = parseInt(x.split(':')[0] || '0', 16);
    if ((first & 0xfe00) === 0xfc00) return false;                  // unique local
    if ((first & 0xffc0) === 0xfe80) return false;                  // link-local
    if ((first & 0xff00) === 0xff00) return false;                  // multicast
    if (x.startsWith('64:ff9b:') || x.startsWith('2001:db8:') || x.startsWith('2002:')) return false;   // translation, documentation, 6to4
    return (first & 0xe000) === 0x2000;                             // global unicast
  }
  return false;
}

/** The address as this server will call it, or why not. */
export function safeUrl(raw: string, insecure = false): URL {
  let u: URL;
  try { u = new URL(String(raw).trim().slice(0, 2000)); } catch { throw new LinkRefused('That is not a web address'); }
  if (u.protocol !== 'https:' && !(insecure && u.protocol === 'http:')) throw new LinkRefused('Only https links can be read');
  if (u.username || u.password) throw new LinkRefused('That link carries a password');
  if (u.port && !insecure) throw new LinkRefused('That link uses an unusual port');
  if (isIP(u.hostname.replace(/^\[|\]$/g, '')) && !insecure) throw new LinkRefused('A link needs a site name, not a number');
  if (!u.hostname.includes('.') && !insecure) throw new LinkRefused('That is not a public site');
  u.hash = '';
  return u;
}

const defaultResolve = async (host: string) => (await dnsLookup(host, { all: true, verbatim: true })).map((a) => a.address);

/** One request to one checked address: the reply's head and body up to the limit. */
function once(u: URL, address: string, limits: FetchLimits, deadline: number): Promise<{ status: number; type: string; location?: string; body: Buffer }> {
  return new Promise((done, fail) => {
    const left = deadline - Date.now();
    if (left <= 0) return fail(new LinkRefused('That site took too long'));
    const make = u.protocol === 'http:' ? httpRequest : httpsRequest;
    const req = make({
      protocol: u.protocol, host: u.hostname, servername: u.hostname, port: u.port || undefined, path: `${u.pathname}${u.search}`, method: 'GET',
      // the address that was checked, whatever the name says now
      // (Node asks for one address or for a list, by `all`: either way it gets the checked one and no other)
      lookup: (_h, o, cb) => {
        const family = isIP(address);
        if ((o as { all?: boolean }).all) (cb as unknown as (e: Error | null, list: { address: string; family: number }[]) => void)(null, [{ address, family }]);
        else (cb as (e: Error | null, a: string, f: number) => void)(null, address, family);
      },
      headers: { 'User-Agent': 'Mozilla/5.0 (compatible; gift-link-reader)', Accept: 'text/html,application/xhtml+xml,image/*;q=0.9', 'Accept-Language': 'en' },
      timeout: left,
    }, (res) => {
      clearTimeout(silent);
      res.on('close', () => clearTimeout(whole));
      const status = res.statusCode || 0;
      const type = String(res.headers['content-type'] || '').split(';')[0].trim().toLowerCase();
      const location = typeof res.headers.location === 'string' ? res.headers.location : undefined;
      if (status >= 300 && status < 400) { res.destroy(); return done({ status, type, location, body: Buffer.alloc(0) }); }
      if (!limits.truncate && Number(res.headers['content-length']) > limits.maxBytes) { res.destroy(); return fail(new LinkRefused('That page is too big to read')); }
      const chunks: Buffer[] = [];
      let size = 0;
      res.on('data', (c: Buffer) => {
        size += c.length;
        if (size > limits.maxBytes) {
          if (!limits.truncate) { res.destroy(); return fail(new LinkRefused('That page is too big to read')); }
          chunks.push(c.subarray(0, c.length - (size - limits.maxBytes)));          // read this far and no further
          res.destroy();
          return done({ status, type, body: Buffer.concat(chunks) });
        }
        chunks.push(c);
      });
      res.on('end', () => done({ status, type, body: Buffer.concat(chunks) }));
      res.on('error', () => fail(new LinkRefused('That site hung up')));
    });
    // a shop that takes the connection and then says nothing (some do this to anything that is not a person's
    // browser) is given up on quickly, so nobody waits out the whole limit for a no
    const silent = setTimeout(() => { fail(new LinkRefused('That shop did not answer')); req.destroy(); }, Math.min(left, limits.answerMs ?? 6000));
    // and the whole reply has the rest of the time, however slowly it drips in
    const whole = setTimeout(() => { fail(new LinkRefused('That site took too long')); req.destroy(); }, left);
    req.on('timeout', () => { req.destroy(); fail(new LinkRefused('That site took too long')); });
    req.on('error', () => fail(new LinkRefused('That site could not be reached')));
    req.on('close', () => { clearTimeout(silent); clearTimeout(whole); });
    req.end();
  });
}

/** GET a public https address, following a few checked redirects. Throws LinkRefused with a plain reason. */
export async function guardedGet(raw: string, limits: FetchLimits, deps: FetchDeps = {}): Promise<Fetched> {
  const insecure = !!deps.insecure;
  const resolve = deps.resolve || defaultResolve;
  const deadline = Date.now() + limits.timeoutMs;
  let u = safeUrl(raw, insecure);
  for (let hop = 0; hop <= (limits.maxHops ?? 3); hop++) {
    let addresses: string[];
    try { addresses = await resolve(u.hostname); } catch { throw new LinkRefused('That site could not be found'); }
    if (!addresses.length) throw new LinkRefused('That site could not be found');
    // every address the name has must be public: one private one among them is how a name is made to point inside
    if (!insecure && !addresses.every(isPublicAddress)) throw new LinkRefused('That is not a public site');
    const r = await once(u, addresses[0], limits, deadline);
    if (r.status >= 300 && r.status < 400) {
      if (!r.location) throw new LinkRefused('That link goes nowhere');
      let next: URL;
      try { next = new URL(r.location, u); } catch { throw new LinkRefused('That link goes nowhere'); }
      u = safeUrl(next.href, insecure);
      continue;
    }
    if (r.status < 200 || r.status >= 300) throw new LinkRefused(r.status === 403 || r.status === 429 || r.status === 503 ? 'That shop would not let us read its page' : 'That page could not be read');
    if (!limits.accept.test(r.type)) throw new LinkRefused('That link is not the kind of page we can read');
    return { status: r.status, type: r.type, body: r.body, url: u.href };
  }
  throw new LinkRefused('That link goes round in circles');
}
