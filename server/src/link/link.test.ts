// Reading a gift from a shop's link. The room server fetches an address somebody typed here and nowhere else, so
// these tests are about what it must refuse (anything that is not a public https site, however it is dressed up),
// what it must stop reading (too big, too slow, the wrong kind), and what it gives back (plain text and a picture,
// never markup, never the link).
import { afterEach, describe, expect, it } from 'vitest';
import { createServer } from 'node:http';
import type { IncomingMessage, Server, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { guardedGet, isPublicAddress, LinkRefused, safeUrl } from './fetch';
import { aboutFrom, FAKE_BLOCKED_LINK, FAKE_GIFT_LINK, fakeGiftLinks, giftLinkReader, plain, readGiftLink } from './gift';

let servers: Server[] = [];
afterEach(() => { for (const s of servers) s.close(); servers = []; });

/** A stand-in shop on this machine (the tests reach it over plain http with `insecure`, which the server never sets). */
async function shop(handler: (req: IncomingMessage, res: ServerResponse) => void): Promise<string> {
  const s = createServer(handler);
  servers.push(s);
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', () => r()));
  return `http://shop.example.com:${(s.address() as AddressInfo).port}`;   // (a name Metascraper takes for a real one; the tests resolve it to this machine)
}
const local = { insecure: true, resolve: async () => ['127.0.0.1'] };
const HTML = { maxBytes: 5000, timeoutMs: 1500, accept: /^text\/html$/ };
const refusal = async (p: Promise<unknown>) => { try { await p; return 'no refusal'; } catch (e) { return e instanceof LinkRefused ? e.message : `threw ${String(e)}`; } };

describe('which addresses are public', () => {
  it('this machine, private networks, link-local, carrier NAT, multicast and their IPv6 forms are not', () => {
    for (const ip of ['127.0.0.1', '127.8.9.1', '10.0.0.5', '172.16.0.1', '172.31.255.255', '192.168.1.10', '169.254.169.254', '100.64.0.1', '0.0.0.0', '224.0.0.1', '255.255.255.255',
      '198.18.0.1', '192.0.2.5', '203.0.113.9', '::1', '::', 'fc00::1', 'fd12:3456::1', 'fe80::1', 'ff02::1', '::ffff:127.0.0.1', '::ffff:10.0.0.1', '2001:db8::1', '64:ff9b::a00:1', 'not an address', '']) {
      expect(isPublicAddress(ip), ip).toBe(false);
    }
    for (const ip of ['93.184.216.34', '8.8.8.8', '172.32.0.1', '100.63.0.1', '2606:2800:220:1::1', '::ffff:8.8.8.8']) expect(isPublicAddress(ip), ip).toBe(true);
  });
  it('only an https link to a named site on the usual port', () => {
    expect(safeUrl(' https://shop.example.com/p/1?x=2#frag ').href).toBe('https://shop.example.com/p/1?x=2');
    for (const [bad, why] of [['http://shop.example.com/', /https/], ['ftp://shop.example.com/', /https/], ['file:///etc/passwd', /https/], ['javascript:alert(1)', /https/],
      ['https://user:pw@shop.example.com/', /password/], ['https://shop.example.com:8443/', /port/], ['https://127.0.0.1/', /site name/], ['https://[::1]/', /site name/],
      ['https://localhost/', /public site/], ['https://intranet/', /public site/], ['not a link', /web address/], ['', /web address/]] as [string, RegExp][]) {
      expect(() => safeUrl(bad), bad).toThrow(why);
    }
  });
});

describe('the guarded fetch', () => {
  it('refuses a name that resolves to a private address, even beside a public one, and never calls it', async () => {
    let hits = 0;
    const base = await shop((_q, res) => { hits++; res.end('secret'); });
    const port = new URL(base).port;
    for (const addrs of [['127.0.0.1'], ['10.0.0.8'], ['93.184.216.34', '169.254.169.254'], ['::1'], []]) {
      const out = await refusal(guardedGet('https://shop.example.com/', HTML, { resolve: async () => addrs }));
      expect(out, addrs.join()).toMatch(/not a public site|could not be found/);
    }
    expect(await refusal(guardedGet(`https://shop.example.com:${port}/`, HTML, { resolve: async () => ['127.0.0.1'] }))).toMatch(/port/);
    expect(hits).toBe(0);
  });

  it('follows a redirect by hand and checks every hop: one that leads inside is refused', async () => {
    const base = await shop((req, res) => {
      if (req.url === '/short') { res.writeHead(302, { Location: '/product' }); return res.end(); }
      if (req.url === '/inside') { res.writeHead(302, { Location: 'https://169.254.169.254/latest/meta-data' }); return res.end(); }
      if (req.url === '/loop') { res.writeHead(302, { Location: '/loop' }); return res.end(); }
      if (req.url === '/file') { res.writeHead(302, { Location: 'file:///etc/passwd' }); return res.end(); }
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end('<title>ok</title>');
    });
    const got = await guardedGet(`${base}/short`, HTML, local);
    expect(got.body.toString()).toBe('<title>ok</title>');
    expect(got.url).toBe(`${base}/product`);
    // (with `insecure` off, as the server runs, the hop to a bare address is refused before anything is sent)
    expect(await refusal(guardedGet(`${base}/inside`, HTML, { ...local, insecure: true }))).not.toBe('no refusal');
    expect(await refusal(guardedGet(`${base}/file`, HTML, local))).toMatch(/https/);
    expect(await refusal(guardedGet(`${base}/loop`, HTML, local))).toMatch(/circles/);
  });

  it('stops at the size limit, the time limit, and the wrong kind of reply', async () => {
    const base = await shop((req, res) => {
      if (req.url === '/big') { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end('x'.repeat(20000)); }
      if (req.url === '/big-said') { res.writeHead(200, { 'Content-Type': 'text/html', 'Content-Length': '999999' }); return res.end(); }
      if (req.url === '/slow') return void setTimeout(() => { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end('late'); }, 4000);
      if (req.url === '/zip') { res.writeHead(200, { 'Content-Type': 'application/zip' }); return res.end('PK'); }
      if (req.url === '/blocked') { res.writeHead(403); return res.end('robot check'); }
      res.writeHead(404); res.end();
    });
    expect(await refusal(guardedGet(`${base}/big`, HTML, local))).toMatch(/too big/);
    expect(await refusal(guardedGet(`${base}/big-said`, HTML, local))).toMatch(/too big/);
    expect(await refusal(guardedGet(`${base}/slow`, { ...HTML, timeoutMs: 300 }, local))).toBe('That shop did not answer');
    expect(await refusal(guardedGet(`${base}/zip`, HTML, local))).toMatch(/kind of page/);
    expect(await refusal(guardedGet(`${base}/blocked`, HTML, local))).toBe('That shop would not let us read its page');
    expect(await refusal(guardedGet(`${base}/missing`, HTML, local))).toBe('That page could not be read');
  });

  it('sends nothing of the player: no cookie, no referrer, one plain agent line', async () => {
    let seen: IncomingMessage['headers'] = {};
    const base = await shop((req, res) => { seen = req.headers; res.writeHead(200, { 'Content-Type': 'text/html' }); res.end('ok'); });
    await guardedGet(`${base}/p`, HTML, local);
    expect(seen.cookie).toBeUndefined();
    expect(seen.referer).toBeUndefined();
    expect(seen.authorization).toBeUndefined();
    expect(seen['user-agent']).toBe('Mozilla/5.0 (compatible; gift-link-reader)');
  });
});

describe('reading a gift from a page (Metascraper)', () => {
  const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEUlEQVR4nGOQW1CBFTEMLQkAMgpNgZLnLu0AAAAASUVORK5CYII=', 'base64');
  const page = (head: string) => `<!doctype html><html><head>${head}</head><body><h1>Shop</h1></body></html>`;

  it('the page\'s own title, description and picture, as plain text and a picture fetched by the server', { timeout: 30000 }, async () => {   // the first read loads the reader's modules: slow in a full run
    const base = await shop((req, res) => {
      if (req.url === '/img/socks.png') { res.writeHead(200, { 'Content-Type': 'image/png' }); return res.end(PNG); }
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(page('<title>Shop | Socks</title><meta property="og:title" content="Fuzzy Socks, 3 pairs"><meta property="og:description" content="Warm. &lt;b&gt;Loud&lt;/b&gt;. Yours."><meta property="og:image" content="/img/socks.png">'));
    });
    const got = await readGiftLink(`${base}/p/1`, local);
    expect(got).toEqual({ ok: true, name: 'Fuzzy Socks, 3 pairs', about: 'Warm. Loud . Yours.', image: `data:image/png;base64,${PNG.toString('base64')}` });
  });

  it('a page with no picture, or a picture that cannot be fetched, is still a gift; a page with no title is not', async () => {
    const base = await shop((req, res) => {
      if (req.url === '/img/x.svg') { res.writeHead(200, { 'Content-Type': 'image/svg+xml' }); return res.end('<svg onload="x"/>'); }
      res.writeHead(200, { 'Content-Type': 'text/html' });
      res.end(req.url === '/blank' ? page('') : page(`<meta property="og:title" content="A Tiny Cactus">${req.url === '/svg' ? '<meta property="og:image" content="/img/x.svg">' : ''}`));
    });
    expect(await readGiftLink(`${base}/plain`, local)).toEqual({ ok: true, name: 'A Tiny Cactus' });
    expect(await readGiftLink(`${base}/svg`, local)).toEqual({ ok: true, name: 'A Tiny Cactus' });          // (only JPEG, PNG or WebP is taken)
    expect(await readGiftLink(`${base}/blank`, local)).toEqual({ ok: false, error: 'That page does not say what it is selling' });
  });

  it('a picture that points inside is not fetched, and a shop that says no is said so in plain words', async () => {
    let inside = 0;
    const base = await shop((req, res) => {
      if (req.url === '/secret') { inside++; res.writeHead(200, { 'Content-Type': 'image/png' }); return res.end(PNG); }
      if (req.url === '/robot') { res.writeHead(503); return res.end('are you human'); }
      res.writeHead(200, { 'Content-Type': 'text/html' });
      res.end(page('<meta property="og:title" content="Socks"><meta property="og:image" content="ftp://127.0.0.1/secret">'));
    });
    expect(await readGiftLink(`${base}/p`, local)).toEqual({ ok: true, name: 'Socks' });
    expect(inside).toBe(0);
    expect(await readGiftLink(`${base}/robot`, local)).toEqual({ ok: false, error: 'That shop would not let us read its page' });
    expect(await readGiftLink('https://localhost/x')).toEqual({ ok: false, error: 'That is not a public site' });
    expect(await readGiftLink('javascript:alert(1)')).toEqual({ ok: false, error: 'Only https links can be read' });
  });

  it('text from a page is plain text: no markup, one line, capped', () => {
    expect(plain('  Socks <script>alert(1)</script>\n\n  <b>3</b> pairs ', 100)).toBe('Socks alert(1) 3 pairs');
    expect(plain('x'.repeat(500), 20)).toHaveLength(20);
    expect(plain(null, 20)).toBe('');
    expect(plain({ a: 1 }, 20)).toBe('');
  });

  it('the fake reader (tests: JB_FAKE_LINKS=1) contacts nobody', async () => {
    expect(await fakeGiftLinks(FAKE_GIFT_LINK)).toMatchObject({ ok: true, name: 'Fuzzy Socks, 3 pairs', about: 'Warm. Loud. Yours.' });
    expect(await fakeGiftLinks(FAKE_BLOCKED_LINK)).toEqual({ ok: false, error: 'That shop would not let us read its page' });
    expect(await giftLinkReader({ JB_FAKE_LINKS: '1' } as NodeJS.ProcessEnv)(FAKE_GIFT_LINK)).toMatchObject({ ok: true });
  });
});

describe('a page bigger than the limit', () => {
  it('is read up to the limit and used when the limit says so (a big shop\'s page), and still refused when it does not (a picture)', async () => {
    const head = '<!doctype html><html><head><meta property="og:title" content="A Sturdy Workbench"></head><body>';
    const base = await shop((_req, res) => { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(head + 'x'.repeat(50_000)); });
    const cut = await guardedGet(`${base}/big`, { ...HTML, maxBytes: 4000, truncate: true }, local);
    expect(cut.body.length).toBe(4000);
    expect(cut.body.toString().startsWith(head)).toBe(true);
    expect(await refusal(guardedGet(`${base}/big`, { ...HTML, maxBytes: 4000 }, local))).toMatch(/too big/);
  });
});

describe('a line about the gift, from a page\'s description', () => {
  it('drops the title it starts by repeating and the shop\'s name on the end', () => {
    const title = 'SPECRAFT Adjustable Black Heavy-Duty Workbench';
    expect(aboutFrom(`${title} | 2000 Lbs Capacity, Rubber Wood Top, for Garage and Office - Amazon.com`, title)).toBe('2000 Lbs Capacity, Rubber Wood Top, for Garage and Office');
    expect(aboutFrom('Warm. Loud. Yours.', 'Fuzzy Socks')).toBe('Warm. Loud. Yours.');
    expect(aboutFrom('Fuzzy Socks', 'Fuzzy Socks')).toBe('');
    expect(aboutFrom('A hand-poured candle - smells of pine', 'Candle')).toBe('A hand-poured candle - smells of pine');   // (a dash in a sentence is not a shop's name)
  });
});

describe('a shop that takes the call and says nothing, or drips its page', () => {
  it('is given up on quickly, with its own words; a reply that never finishes is cut off at the whole limit', async () => {
    const base = await shop((req, res) => {
      if (req.url === '/silent') return;                                            // never answers
      res.writeHead(200, { 'Content-Type': 'text/html' });
      res.write('<title>slow</title>');
      const t = setInterval(() => res.write('x'), 50);                               // answers, then drips for ever
      res.on('close', () => clearInterval(t));
    });
    const t0 = Date.now();
    expect(await refusal(guardedGet(`${base}/silent`, { ...HTML, timeoutMs: 5000, answerMs: 300 }, local))).toBe('That shop did not answer');
    expect(Date.now() - t0).toBeLessThan(2000);
    const t1 = Date.now();
    expect(await refusal(guardedGet(`${base}/drip`, { ...HTML, timeoutMs: 600, maxBytes: 1_000_000 }, local))).toBe('That site took too long');
    expect(Date.now() - t1).toBeLessThan(3000);
  });
});
