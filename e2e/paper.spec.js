// AI Art Critic on paper: the two draw on a real page, photograph it from their phones and look at the photo before it
// goes to the critic. In a night of fights in person it is one of the fights.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const NAMES = ['Alice', 'Bob', 'Charlie'];
const shot = async (page, name) => { if (process.env.SHOT_DIR) await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); };

/** A photo of a page as a phone's camera gives it: big, with a table around the paper. `turns` draws it on its side. */
async function photo(page, hue) {
  const b64 = await page.evaluate(async (h) => {
    const c = document.createElement('canvas'); c.width = 3000; c.height = 4000;
    const x = c.getContext('2d');
    x.fillStyle = '#6b4a30'; x.fillRect(0, 0, 3000, 4000);
    x.fillStyle = '#f4f1ea'; x.fillRect(300, 500, 2400, 3000);
    x.strokeStyle = `hsl(${h} 60% 30%)`; x.lineWidth = 34; x.lineCap = 'round';
    x.beginPath(); x.arc(1500, 1700, 560, 0, 7); x.stroke();
    x.beginPath(); x.arc(1500, 2750, 480, 0, 7); x.stroke();
    for (const s of [-1, 1]) { x.beginPath(); x.moveTo(1500 + s * 260, 1200); x.lineTo(1500 + s * 700, 700); x.moveTo(1500 + s * 480, 950); x.lineTo(1500 + s * 800, 1000); x.stroke(); }
    const blob = await new Promise((r) => { c.toBlob(r, 'image/jpeg', 0.95); });
    const u = new Uint8Array(await blob.arrayBuffer()); let s = '';
    for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode(...u.subarray(i, i + 8192));
    return btoa(s);
  }, hue);
  return { name: 'page.jpg', mimeType: 'image/jpeg', buffer: Buffer.from(b64, 'base64') };
}
const size = (page, url) => page.evaluate(async (u) => { const i = new Image(); i.src = u; await i.decode(); return [i.width, i.height]; }, url);

test('Setup: AI Art Critic is on paper when fights are in person, on phones when they are not, and as the host says', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const host = await ctx.newPage();
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.showTab(host, 'games');
    await expect(host.locator('#setting-critic-draw')).toHaveCount(0);           // not ticked: nothing to choose
    await host.locator('#setting-duel-app-draw_off').check();
    const how = host.locator('#setting-critic-draw');
    await expect(how).toHaveValue('paper');
    await how.scrollIntoViewIfNeeded();
    await shot(host, 'paper-setup');
    await host.locator('#setting-fight-games').selectOption('any');
    await expect(how).toHaveValue('phone');
    await how.selectOption('paper');
    await host.locator('#setting-fight-games').selectOption('room');
    await how.selectOption('phone');
    await expect(how).toHaveValue('phone');
  } finally { await ctx.close(); }
});

test('two duellists draw on paper: asked for a page, pens down, a photo looked at, turned and sent, and the critic judges', async ({ browser }) => {
  test.setTimeout(120000);
  const t = await H.setupTable(browser, NAMES, { 'fight-games': 'room', 'duel-pick': 'defender', 'duel-games': 'Thumb War', 'duel-app-draw_off': 'on', 'critic-draw': 'paper', 'ai-critic-key': 'sk-e2e-secret-key' });
  try {
    await H.startGame(t.host, t.roomCode);
    const turn = await H.drawGift(t.host, t.roomCode, 'Snow globe');
    const p = await H.playersByName(t.roomCode);
    const opener = NAMES.find((n) => p[n].id === turn.openerId), [bidder, watcher] = NAMES.filter((n) => n !== opener);
    await H.submitBid(t.pages[bidder], 2); await H.submitBid(t.pages[watcher], 0);
    await H.revealBids(t.host);
    await H.clickStartDuel(t.host);
    const [d, b] = [t.pages[opener], t.pages[bidder]];
    await expect(d.getByTestId('duel-game-1')).toContainText('AI Art Critic');
    await d.getByTestId('duel-game-1').click();
    await H.waitForGame(t.roomCode, (g) => (g.minigame?.phase === 'consent' ? g : false), { label: 'asking for paper', timeout: 20000 });
    for (const x of [d, b]) {
      await expect(x.getByTestId('drawoff-consent')).toContainText('real paper');
      await expect(x.getByTestId('drawoff-consent')).toContainText('the photo of your drawing');
    }
    await expect(t.tv.getByTestId('tv-drawoff-status')).toContainText('to find paper and a pen');
    await shot(d, 'paper-ask'); await shot(t.tv, 'paper-tv-ask');
    for (const x of [d, b]) await x.getByTestId('drawoff-consent-ok').click();
    await H.waitForGame(t.roomCode, (g) => (g.minigame?.phase === 'drawing' ? g : false), { label: 'drawing', timeout: 15000 });
    await expect(d.getByTestId('paper-shoot')).toBeVisible();
    await expect(d.locator('#drawing-canvas')).toBeHidden();
    await expect(t.tv.getByTestId('tv-drawoff-status')).toHaveText('Drawing on paper');
    await shot(d, 'paper-drawing'); await shot(t.tv, 'paper-tv-drawing');

    // the clock runs out: nothing is sent, nobody loses, the photos have their own time
    await H.dbPatch(t.roomCode, { 'minigame/drawingEndTime': Date.now() - 1000 });
    await H.waitForGame(t.roomCode, (g) => (g.minigame?.phase === 'photo' ? g : false), { label: 'pens down', timeout: 15000 });
    await expect(d.getByTestId('pens-down')).toBeVisible();
    await expect(t.tv.getByTestId('tv-drawoff-status')).toContainText('Pens down!');
    await shot(d, 'paper-pens-down');

    // a file that is no picture is refused in words; then the photo, looked at and turned
    await d.getByTestId('paper-camera').setInputFiles({ name: 'x.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('not a picture') });
    await expect(d.getByTestId('paper-pad')).toContainText('could not be used');
    await d.getByTestId('paper-camera').setInputFiles(await photo(d, 200));
    await expect(d.getByTestId('paper-shot')).toBeVisible();
    await expect(d.getByTestId('paper-pad')).not.toContainText('could not be used');
    const before = await d.getByTestId('paper-shot').getAttribute('src');
    expect(await size(d, before)).toEqual([960, 1280]);
    await shot(d, 'paper-look');
    await d.getByTestId('paper-turn').click();
    await expect.poll(async () => size(d, await d.getByTestId('paper-shot').getAttribute('src'))).toEqual([1280, 960]);
    for (let i = 0; i < 3; i++) { await expect(d.getByTestId('paper-turn')).toBeEnabled(); await d.getByTestId('paper-turn').click(); }
    await expect.poll(async () => size(d, await d.getByTestId('paper-shot').getAttribute('src'))).toEqual([960, 1280]);
    expect((await H.dbGet(t.roomCode, 'minigame')).submissions ?? null).toBeNull();     // nothing goes before Send
    await expect(d.getByTestId('paper-send')).toBeEnabled();
    await d.getByTestId('paper-send').click();
    const well = t.tv.getByTestId(`tv-drawcard-${p[opener].id}`);
    await expect(well.locator('> img')).toBeVisible({ timeout: 8000 });
    await t.tv.waitForTimeout(600);
    // a tall photo is shown whole in its card, not cropped
    const fit = await well.evaluate((el) => { const [w, i] = [el.getBoundingClientRect(), el.querySelector('img').getBoundingClientRect()]; return i.bottom - w.bottom; });
    expect(fit).toBeLessThanOrEqual(1);
    await shot(t.tv, 'paper-tv-photo'); await shot(d, 'paper-sent');
    await b.getByTestId('paper-album').setInputFiles(await photo(b, 20));
    await b.getByTestId('paper-send').click();
    const mg = await H.waitForGame(t.roomCode, (g) => (g.minigame?.phase === 'results' ? g.minigame : false), { label: 'judged', timeout: 20000 });
    for (const n of [opener, bidder]) {
      expect(mg.submissions[p[n].id]).toMatch(/^data:image\/jpeg;base64,/);
      expect(mg.submissions[p[n].id].length).toBeLessThan(450_001);
      expect(mg.scores[p[n].id].rating).toBeGreaterThanOrEqual(0);
    }
    await t.tv.waitForTimeout(1500);
    await shot(t.tv, 'paper-tv-results');
    expect(Object.values(await H.dbGet(t.roomCode, 'roomPlayed'))).toEqual(['AI Art Critic']);
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});
