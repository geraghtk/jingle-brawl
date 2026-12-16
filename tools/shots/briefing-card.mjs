// The shared screen's pre-race card at many window shapes: is every part inside the card, the card inside the screen, and nothing on top of anything else?
import { chromium } from '@playwright/test';
const out = process.argv[2], base = 'http://localhost:5173';
const b = await chromium.launch();
const host = await (await b.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
await host.goto(`${base}/host.html`);
for (const step of ['where', 'games', 'rules']) { const t = host.getByTestId(`setup-tab-${step}`); if (await t.count()) await t.click(); }   // (Setup's three steps, in order: the game can be made once the last is seen)
await host.getByRole('button', { name: /Create New Game/i }).click();
await host.waitForSelector('#game-screen');
const room = (await host.locator('#room-code-display').textContent()).trim();
const tv = await (await b.newContext({ viewport: { width: 1366, height: 650 } })).newPage();
await tv.goto(`${base}/tv.html?room=${room}`);
for (const [i, name] of [[1, 'Kevin'], [2, 'Bartholomew the Third']]) {
  const ph = await (await b.newContext({ viewport: { width: 390, height: 844 } })).newPage();
  await ph.goto(`${base}/player.html?room=${room}&testId=${i}&name=${encodeURIComponent(name)}`);
  await ph.getByRole('button', { name: /join/i }).first().click();
}
await host.locator('#lobby-roster-list .roster-row').nth(1).waitFor();
await host.getByTestId('lab-open').click();
await host.getByTestId('lab-game').selectOption('north_pole_snowboard_cross');
await host.getByTestId('lab-start').click();
await tv.getByTestId('snowcross-showcase').waitFor({ timeout: 8000 });
await tv.waitForTimeout(1500);
let bad = 0;
for (const [w, h] of [[1366, 650], [1440, 900], [1024, 768], [1280, 800], [1600, 1200], [1920, 1080], [960, 540], [800, 450], [2560, 1080], [1280, 600], [1100, 900], [768, 1024]]) {
  await tv.setViewportSize({ width: w, height: h });
  await tv.waitForTimeout(400);
  const r = await tv.evaluate(() => {
    const card = document.querySelector('.brief-card'), c = card.getBoundingClientRect();
    const kids = [...card.children].map((e) => ({ n: e.className.split(' ')[0], r: e.getBoundingClientRect() })).filter((k) => k.r.width && k.r.height);
    const outside = kids.filter((k) => k.r.bottom > c.bottom + 1 || k.r.right > c.right + 1 || k.r.left < c.left - 1 || k.r.top < c.top - 1).map((k) => k.n);
    const over = [];
    for (let i = 0; i < kids.length; i++) for (let j = i + 1; j < kids.length; j++) {
      const a = kids[i].r, b2 = kids[j].r;
      if (Math.min(a.right, b2.right) - Math.max(a.left, b2.left) > 2 && Math.min(a.bottom, b2.bottom) - Math.max(a.top, b2.top) > 2) over.push(`${kids[i].n}+${kids[j].n}`);
    }
    // text cut off inside its own box
    const cut = [...card.querySelectorAll('.brief-how li, .brief-title, .sx-show-one')].filter((e) => e.scrollHeight > e.clientHeight + 2 || e.scrollWidth > e.clientWidth + 2).map((e) => `${e.className.split(' ')[0]} ${e.scrollWidth}x${e.scrollHeight} in ${e.clientWidth}x${e.clientHeight}`);
    return { card: [Math.round(c.top), Math.round(c.bottom), Math.round(c.left), Math.round(c.right)], outside, over, cut };
  });
  const ok = r.card[0] >= 0 && r.card[1] <= h && r.card[2] >= 0 && r.card[3] <= w && !r.outside.length && !r.over.length && !r.cut.length;
  if (!ok) bad++;
  console.log(`${w}x${h}`.padEnd(10), ok ? 'ok  ' : 'BAD ', JSON.stringify(r));
  if (out && (!ok || w === 1440 || w === 1366 || w === 1024)) await tv.screenshot({ path: `${out}/tv-${w}x${h}.png` });
}
console.log(bad ? `${bad} sizes bad` : 'all sizes ok');
await b.close();
