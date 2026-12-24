// A check of a deployed YuleDuel through real screens, with no debug API: make a room, three phones join, the
// shared screen opens, the host starts, and every screen is photographed.
//   node tools/shots/live-smoke.mjs https://yuleduel.fly.dev <outDir>
import { chromium } from '@playwright/test';
import { mkdirSync } from 'node:fs';

const [base, out] = process.argv.slice(2);
if (!base || !out) { console.error('usage: live-smoke.mjs <baseUrl> <outDir>'); process.exit(2); }
mkdirSync(out, { recursive: true });
const browser = await chromium.launch(process.env.JB_CHROME ? { channel: 'chrome' } : {});
const errors = [];
const quiet = async (ctx) => { await ctx.addInitScript(() => { try { localStorage.setItem('jb_notice', '999'); } catch { /* shows */ } }); return ctx; };
const watch = (page, who) => { page.on('pageerror', (e) => errors.push(`${who}: ${e.message}`)); page.on('console', (m) => { if (m.type() === 'error') errors.push(`${who} console: ${m.text()}`); }); };

const host = await (await quiet(await browser.newContext({ viewport: { width: 1440, height: 900 } }))).newPage();
watch(host, 'host');
await host.goto(`${base}/host.html`);
for (const step of ['where', 'games', 'rules']) { const t = host.getByTestId(`setup-tab-${step}`); if (await t.count()) await t.click(); }   // (Setup's three steps, in order: the game can be made once the last is seen)
await host.getByRole('button', { name: /Create New Game/i }).click();
await host.waitForSelector('#game-screen', { state: 'visible', timeout: 20000 });
const room = (await host.locator('#room-code-display').textContent()).trim();
console.log('room code length', room.length);

const tv = await (await quiet(await browser.newContext({ viewport: { width: 1280, height: 720 } }))).newPage();
watch(tv, 'tv');
await tv.goto(`${base}/tv.html?room=${room}`);

const phones = [];
for (const [i, name] of ['Holly', 'Sam', 'Nico'].entries()) {
  const p = await (await quiet(await browser.newContext({ viewport: { width: 390, height: 844 } }))).newPage();
  watch(p, name);
  await p.goto(`${base}/player.html?room=${room}&testId=${i}&name=${name}`);
  await p.getByRole('button', { name: /Join Game/i }).click();
  await p.waitForSelector('#game-screen', { state: 'visible', timeout: 20000 });
  phones.push(p);
}
await host.waitForTimeout(1500);
await host.screenshot({ path: `${out}/1-host-lobby.png` });
await tv.screenshot({ path: `${out}/1-tv-lobby.png` });
await host.getByRole('button', { name: /Start Game/i }).click();
await host.waitForTimeout(6000);
// the how-to-play film comes first (Setup's default): is it really moving, then on to the game. A browser without H.264 cannot play it (JB_CHROME=1 uses the Chrome installed here)
const skip = host.getByTestId('film-skip');
if (await skip.count()) {
  const at = () => tv.evaluate(() => document.querySelector('[data-testid=tv-film] video')?.currentTime ?? -1);
  const was = await at();
  await tv.waitForTimeout(1500);
  const now = await at();
  console.log(now > was ? `the film is playing (${now.toFixed(1)} s in)` : 'THE FILM IS NOT PLAYING');
  await tv.screenshot({ path: `${out}/2-tv-film.png` });
  await skip.click();
  await host.waitForTimeout(3000);
}
await host.screenshot({ path: `${out}/2-host-started.png` });
await tv.screenshot({ path: `${out}/2-tv-started.png` });
for (const [i, p] of phones.entries()) await p.screenshot({ path: `${out}/2-phone-${i}.png` });
console.log(errors.length ? `ERRORS\n${errors.join('\n')}` : 'no page errors');
await browser.close();
