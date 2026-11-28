// The duel wheel in motion, for judging it (a still cannot show a jump, a snap or a landing nobody sees):
//   node tools/shots/wheel-burst.mjs out_dir [--n 2,6,11] [--stages tv,console,phone] [--every 120] [--index 1]
// Against `npm run dev`: opens the wheel check page (web/wheel-check.html) for each count at each size (the shared
// screen about 700 px, the console 300, a phone 230), spins it, and photographs the wheel's stage every `--every` ms
// from just before the spin to after the hold, as out_dir/<stage>-<n>/f-<ms>.jpg (ms from the spin). Then:
//   python tools/shots/sheet.py out_dir/tv-6 0 7000 --prefix f
import { chromium } from '@playwright/test';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

const args = process.argv.slice(2);
const opt = (k, d) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : d);
const out = args[0] && !args[0].startsWith('--') ? args[0] : 'wheel-burst';
const base = opt('base', 'http://localhost:5173');
const counts = String(opt('n', '2,6,11')).split(',').map(Number);
const stages = String(opt('stages', 'tv,console,phone')).split(',');
const every = Number(opt('every', 120));
const SIZE = { tv: 700, console: 300, phone: 230 };
const SPIN_MS = 4800, HOLD_MS = 1600;

const browser = await chromium.launch();
for (const stage of stages) {
  for (const n of counts) {
    const index = Number(opt('index', Math.min(n - 1, 1)));
    const dir = join(out, `${stage}-${n}`);
    mkdirSync(dir, { recursive: true });
    const viewport = stage === 'phone' ? { width: 390, height: 700 } : stage === 'tv' ? { width: 1000, height: 1000 } : { width: 600, height: 560 };
    const page = await (await browser.newContext({ viewport, deviceScaleFactor: stage === 'phone' ? 2 : 1 })).newPage();
    page.on('pageerror', (e) => console.log(`${stage}-${n} ERROR`, e.message));
    await page.goto(`${base}/wheel-check.html?n=${n}&index=${index}&stage=${stage}&size=${SIZE[stage]}`);
    await page.waitForSelector('[data-testid="duel-wheel"]');
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(400);
    const frame = page.locator('.wc-frame');
    const at = await page.evaluate(() => window.__spin(Date.now() + 300));
    let shots = 0;
    for (;;) {
      const ms = (await page.evaluate(() => Date.now())) - at;
      if (ms > SPIN_MS + HOLD_MS + 1400) break;
      const name = `f-${String(Math.max(0, ms + 1000)).padStart(6, '0')}.jpg`;      // +1000: the frames before the spin sort first
      await frame.screenshot({ path: join(dir, name), type: 'jpeg', quality: 70 });
      shots++;
      const spent = (await page.evaluate(() => Date.now())) - at - ms;
      await page.waitForTimeout(Math.max(0, every - spent));
    }
    console.log(`${stage}-${n}: ${shots} frames (file times are ms from the spin + 1000)`);
    await page.context().close();
  }
}
await browser.close();
