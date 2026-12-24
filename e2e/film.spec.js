// @ts-check
// The how-to-play film (core/film.ts, host/Film.tsx). The suite's browser has no H.264, so a small WebM stands in for
// the film: what is tested is the room, the screens and the buttons around it.
const path = require('path');
const { readFileSync } = require('fs');
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const CLIP = readFileSync(path.join(__dirname, 'fixtures/film.webm'));
const shot = async (page, name) => { if (process.env.SHOT_DIR) await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); };
/** A table whose shared screen can play the film. */
async function tableWithFilm(browser, settings = {}) {
  const t = await H.setupTable(browser, ['Alice', 'Bob', 'Charlie'], settings);
  await t.tv.route('**/site/tour.mp4', (r) => r.fulfill({ body: CLIP, contentType: 'video/webm' }));
  await t.tv.reload();
  await t.tv.waitForSelector('#tv-stage');
  return t;
}
const press = (host) => host.getByRole('button', { name: /Start Game/i }).click();

test('Setup starts with the film on; after Start it fills the shared screen, the phones say to watch, and Skip goes on to the opening word', async ({ browser }) => {
  test.setTimeout(90000);
  const t = await tableWithFilm(browser, { 'opening-film': 'on', 'max-bid': '5' });
  try {
    const { host, tv, roomCode, pages } = t;
    expect(await H.dbGet(roomCode, 'settings/openingFilm')).toBe(true);
    await expect(host.getByTestId('film-line')).toContainText('plays when you press Start');
    await shot(host, 'film-console-lobby');
    await press(host);
    await expect(tv.getByTestId('tv-film')).toBeVisible();
    const g = await H.waitForGame(roomCode, (x) => (x.film?.rolling ? x : false), { label: 'the film is running' });
    expect(g.intro ?? null).toBeNull();
    await expect(host.getByTestId('film-left')).toHaveText(/^2:[45]\d$/);
    await expect(host.getByTestId('draw-here')).toHaveCount(0);
    await expect(host.getByTestId('draw')).toBeDisabled();
    await expect(pages.Alice.getByTestId('film-on')).toContainText('Watch the shared screen');
    await expect(tv.getByTestId('film-join')).toHaveCount(0);
    // it is a picture over the whole screen, moving, and nothing lies on it
    const box = await tv.getByTestId('tv-film').boundingBox(), size = tv.viewportSize();
    expect([box.width, box.height]).toEqual([size.width, size.height]);
    const at = () => tv.locator('[data-testid=tv-film] video').evaluate((v) => /** @type {HTMLVideoElement} */ (v).currentTime);
    const was = await at();
    await expect.poll(at).toBeGreaterThan(was);
    await shot(tv, 'film-tv'); await shot(host, 'film-console'); await shot(pages.Alice, 'film-phone');

    await host.getByTestId('film-skip').click();
    await expect(tv.getByTestId('tv-film')).toHaveCount(0);
    await expect(tv.getByTestId('tv-intro')).toBeVisible();
    await expect(tv.getByTestId('tv-film-differs')).toContainText('Bid up to 5 chips');
    await tv.waitForTimeout(900);
    await shot(tv, 'film-differs');
    expect(await tv.evaluate(() => document.documentElement.scrollHeight <= innerHeight)).toBe(true);
    await expect(host.getByTestId('intro-card')).toBeVisible();
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});

test('a film no screen can play is passed over: the game goes on by itself', async ({ browser }) => {
  const t = await H.setupTable(browser, ['Alice', 'Bob'], { 'opening-film': 'on' });
  try {
    await t.tv.route('**/site/tour.mp4', (r) => r.abort());
    await t.tv.reload();
    await t.tv.waitForSelector('#tv-stage');
    await press(t.host);
    await expect(t.host.getByTestId('film-card')).toContainText('moves on by itself');
    await expect(t.tv.getByTestId('tv-intro')).toBeVisible({ timeout: 20000 });
    expect((await H.dbGet(t.roomCode, 'filmSeen')) ?? null).toBeNull();
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});

test('the lobby: Play the film shows it with the join code on it, and once it has played through, Start goes straight on', async ({ browser }) => {
  test.setTimeout(90000);
  const t = await tableWithFilm(browser);                     // (not set for the start: the button is there all the same)
  try {
    const { host, tv, roomCode, pages } = t;
    await host.getByTestId('film-play').click();
    await H.waitForGame(roomCode, (x) => (x.film?.rolling ? x : false), { label: 'the film is running' });
    await expect(tv.getByTestId('film-join')).toContainText(roomCode);
    await expect(pages.Bob.getByTestId('film-on')).toBeVisible();
    await expect(host.getByTestId('film-play')).toHaveCount(0);
    await shot(tv, 'film-tv-lobby'); await shot(host, 'film-console-lobby-on'); await shot(pages.Bob, 'film-phone-lobby');
    // (as if its three minutes had passed: the clip ends, the screen says so, and the room believes it)
    await H.dbPatch(roomCode, { 'film/at': Date.now() - 171_000 });
    await H.waitForGame(roomCode, (x) => x.film == null, { label: 'the film is over', timeout: 40000 });
    await expect(tv.getByTestId('tv-film')).toHaveCount(0);
    expect(await H.dbGet(roomCode, 'filmSeen')).toBe(true);
    await press(host);
    await expect(tv.getByTestId('tv-intro')).toBeVisible();
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});

test('a browser that will not play sound before a touch: the film runs silent, and one button turns the sound on', async ({ browser }) => {
  const t = await H.setupTable(browser, ['Alice', 'Bob'], { 'opening-film': 'on' });
  try {
    const { host, tv, roomCode } = t;
    await tv.route('**/site/tour.mp4', (r) => r.fulfill({ body: CLIP, contentType: 'video/webm' }));
    await tv.addInitScript(() => {
      const play = HTMLMediaElement.prototype.play;
      HTMLMediaElement.prototype.play = function () { return this.muted ? play.call(this) : Promise.reject(new DOMException('no touch yet', 'NotAllowedError')); };
    });
    await tv.reload();
    await tv.waitForSelector('#tv-stage');
    await press(host);
    const on = tv.getByTestId('film-sound');
    await expect(on).toBeVisible({ timeout: 10000 });
    await H.waitForGame(roomCode, (x) => (x.film?.rolling ? x : false), { label: 'the film is running' });
    await shot(tv, 'film-tv-silent');
    await on.click();
    await expect(on).toHaveCount(0);
    expect(await tv.locator('[data-testid=tv-film] video').evaluate((v) => /** @type {HTMLVideoElement} */ (v).muted)).toBe(false);
  } finally { await t.close(); }
});
