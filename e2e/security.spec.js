// @ts-check
// The served pages work under the server's Content-Security-Policy: the host console, a phone, the
// TV, the rule pages (fonts from Google, the room's WebSocket, QR codes and avatars as images), and
// nothing on them trips the policy. The Print button on the quick-reference card still prints.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

/** Record every CSP violation a page reports (set up before any of its scripts run). */
async function watchCsp(ctx) {
  await ctx.addInitScript(() => {
    window.__csp = [];
    document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`));
  });
}
const violations = (page) => page.evaluate(() => window.__csp);

test('every page runs under the CSP without a violation', async ({ browser }) => {
  test.setTimeout(90000);
  const res = await fetch(`${H.BASE}/player.html`);
  expect(res.headers.get('content-security-policy')).toContain("script-src 'self'");
  expect(res.headers.get('referrer-policy')).toBe('no-referrer');

  const { host, hostCtx, roomCode, errors } = await H.createGame(browser);
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  const tvCtx = await browser.newContext({ viewport: { width: 1600, height: 900 } });
  try {
    for (const c of [ctx, tvCtx]) await watchCsp(c);
    const phone = await ctx.newPage();
    await phone.goto(`${H.BASE}/player.html?room=${roomCode}&testId=1&name=Alice`);
    await phone.getByRole('button', { name: /Join Game/i }).click();
    await phone.waitForSelector('#game-screen', { state: 'visible' });
    const tv = await tvCtx.newPage();
    await tv.goto(`${H.BASE}/tv.html?room=${roomCode}`);
    await expect(tv.getByText('Alice').first()).toBeVisible();      // the TV's socket is live
    await expect(host.getByText('Alice').first()).toBeVisible();
    expect(await violations(phone)).toEqual([]);
    expect(await violations(tv)).toEqual([]);
    await watchCsp(hostCtx);
    await host.reload();                                               // the console, watched this time
    await host.getByRole('button', { name: /Rejoin Game/i }).click();
    await expect(host.getByText('Alice').first()).toBeVisible();
    expect(await violations(host)).toEqual([]);

    const rules = await ctx.newPage();
    await rules.goto(`${H.BASE}/rules.html`);
    expect(await violations(rules)).toEqual([]);
    // the rule pages wear the app's look from one stylesheet, with the sticker icons (all our own files)
    await expect(rules.locator('.pg-brand')).toHaveText('YuleDuel');
    expect(await rules.evaluate(() => getComputedStyle(document.querySelector('.card')).borderRadius)).not.toBe('0px');
    expect(await rules.evaluate(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0))).toBe(true);
    await rules.locator('.toc a[href="#endgame"]').click();
    await expect(rules.locator('#endgame')).toBeInViewport();
    const privacy = await ctx.newPage();
    await privacy.goto(`${H.BASE}/privacy.html`);
    await expect(privacy.locator('.pg-brand')).toHaveText('YuleDuel');
    expect(await violations(privacy)).toEqual([]);
    // the Play anywhere guide: the same family, its diagrams drawn in the page, nothing from another site
    const guide = await ctx.newPage();
    expect((await guide.goto(`${H.BASE}/play-anywhere.html`)).status()).toBe(200);
    await expect(guide).toHaveTitle(/^YuleDuel/);
    await expect(guide.locator('.pg-brand')).toHaveText('YuleDuel');
    await expect(guide.locator('tr[data-game]')).toHaveCount(10);
    expect(await guide.evaluate(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0))).toBe(true);
    await guide.locator('.toc a[href="#games"]').click();
    await expect(guide.locator('#games')).toBeInViewport();
    expect(await violations(guide)).toEqual([]);
    expect((await ctx.request.get(`${H.BASE}/JingleBrawlV2.html`)).status()).toBe(404);   // the old export is retired

    const card = await ctx.newPage();
    await card.goto(`${H.BASE}/quick-reference.html`);
    await card.evaluate(() => { window.__printed = 0; window.print = () => { window.__printed++; }; });
    await card.locator('#print').click();
    expect(await card.evaluate(() => window.__printed)).toBe(1);
    expect(await violations(card)).toEqual([]);
    expect(errors).toEqual([]);

    // a phone's uncaught error reaches the server (counted in /metrics, which answers this machine)
    const count = async () => Number((await (await fetch(`${H.BASE}/metrics`)).text())
      .match(/jb_client_errors_total\{page="player"\} (\d+)/)?.[1] || 0);
    const before = await count();
    await phone.evaluate(() => setTimeout(() => { throw new Error('test: a bug on a phone'); }));
    await expect.poll(count).toBe(before + 1);
  } finally {
    await Promise.all([ctx.close(), tvCtx.close(), hostCtx.close()]);
  }
});

test('the front door, the terms and the 404 page: clean under the CSP, and the ways in work', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    await watchCsp(ctx);
    const home = await ctx.newPage();
    const failed = [];
    home.on('requestfailed', (r) => failed.push(r.url()));
    home.on('response', (r) => { if (r.status() >= 400) failed.push(`${r.status()} ${r.url()}`); });
    const res = await home.goto(`${H.BASE}/`);
    expect(res.status()).toBe(200);
    await expect(home).toHaveTitle(/^YuleDuel/);
    await expect(home.locator('.pg-brand')).toHaveText('YuleDuel');
    await expect(home.locator('meta[property="og:image"]')).toHaveAttribute('content', 'https://yuleduel.com/og.png');   // (a whole address: apps that preview a link do not resolve a relative one)
    await expect(home.locator('link[rel="canonical"]')).toHaveAttribute('href', 'https://yuleduel.com/');
    // every picture loads (the lazy ones too), and nothing on the page is wider than a phone
    await home.evaluate(() => { for (const i of document.images) i.loading = 'eager'; });
    await expect.poll(() => home.evaluate(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0))).toBe(true);
    expect(await home.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    expect((await ctx.request.get(`${H.BASE}/og.png`)).status()).toBe(200);
    expect(failed).toEqual([]);
    expect(await violations(home)).toEqual([]);

    // a short code is answered on the page; a whole one (typed any way) goes to the join page
    await home.locator('#join-code').fill('ab');
    await home.locator('#join-form button[type=submit]').click();
    await expect(home.locator('#join-note')).toContainText('six characters');
    await expect(home).toHaveURL(`${H.BASE}/`);
    await home.locator('#join-code').fill('w3-x y9z');   // a code has digits too (the box once dropped them, so AB3D could not be joined)
    await expect(home.locator('#join-code')).toHaveValue('W3XY9Z');
    await home.locator('#join-form button[type=submit]').click();
    await home.waitForURL(/\/join\?room=W3XY9Z$/);
    expect(await violations(home)).toEqual([]);

    await home.goto(`${H.BASE}/`);
    // the games: two matching cards of tiles, the ten built-in ones each a link to its rules; no sideways rail
    await expect(home.locator('.way-app')).toContainText('On your devices');
    await expect(home.locator('.hm-built a')).toHaveCount(10);
    for (const href of await home.locator('.hm-built a').evaluateAll((as) => as.map((a) => a.getAttribute('href')))) expect(href).toMatch(/^\/rules\.html#game-\w+$/);
    await expect(home.locator('.way-room .hm-own li')).toHaveCount(8);
    await expect(home.locator('.hm-rail')).toHaveCount(0);
    await expect(home.locator('.s-steal .s-card')).toHaveText([/Grump's Gambit\s*Steal a gift/i, /Reindeer Reprisal\s*Strike back/i, /Party MVP\s*The G\.O\.A\.T\./i]);
    await expect(home.locator('.hm-built .tag')).toHaveCount(0);
    // playing together or apart has its own section, with the way to the guide
    await expect(home.locator('#anywhere')).toContainText('On a video call');
    await expect(home.locator('#anywhere a.btn')).toHaveAttribute('href', '/play-anywhere.html');
    await expect(home.locator('.hm-step > .hm-n')).toHaveText(['1', '2', '3', '4']);
    // the top bar: white, tall with the full logo at the top of the page, slimmer with the wordmark once it scrolls, and back
    const bar = home.locator('.hm-bar');
    await expect(bar).not.toHaveClass(/hm-small/);
    expect(await bar.evaluate((b) => getComputedStyle(b).backgroundColor)).not.toMatch(/^(transparent|rgba\(0, 0, 0, 0\))$/);
    await expect(bar.locator('.hm-bar-logo')).toBeVisible();
    await expect(bar.locator('.pg-brand')).toBeHidden();
    const tall = (await bar.boundingBox()).height;
    await home.evaluate(() => scrollTo(0, 600));
    await expect(bar).toHaveClass(/hm-small/);
    await expect(bar.locator('.pg-brand')).toBeVisible();
    await expect(bar.locator('.hm-bar-logo')).toBeHidden();
    await expect.poll(async () => (await bar.boundingBox()).height).toBeLessThan(tall - 10);
    await home.evaluate(() => scrollTo(0, 0));
    await expect(bar).not.toHaveClass(/hm-small/);
    await home.locator('.hm-hero').getByRole('link', { name: 'Host a gift exchange' }).click();
    await home.waitForURL(/\/host\.html$/);

    const terms = await ctx.newPage();
    expect((await terms.goto(`${H.BASE}/terms.html`)).status()).toBe(200);
    await expect(terms).toHaveTitle(/^YuleDuel/);
    await expect(terms.locator('[data-todo="governing-law"]')).toBeVisible();
    await expect(terms.locator('main a[href="mailto:grump@yuleduel.com"]')).toBeVisible();
    expect(await terms.evaluate(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0))).toBe(true);
    expect(await violations(terms)).toEqual([]);

    // an unknown page, however deep, is the 404 page (its pictures and styles from the root) with status 404
    const lost = await ctx.newPage();
    const miss = await lost.goto(`${H.BASE}/no/such/page`);
    expect(miss.status()).toBe(404);
    await expect(lost.getByRole('heading', { level: 1 })).toHaveText(H.quipPattern('notFound'));
    expect(await lost.evaluate(() => [...document.images].every((i) => i.complete && i.naturalWidth > 0))).toBe(true);
    expect(await lost.evaluate(() => getComputedStyle(document.querySelector('.card')).borderRadius)).not.toBe('0px');
    expect(await violations(lost)).toEqual([]);

    const robots = await ctx.request.get(`${H.BASE}/robots.txt`);
    expect(robots.status()).toBe(200);
    expect(await robots.text()).toContain('User-agent');
  } finally {
    await ctx.close();
  }
});
