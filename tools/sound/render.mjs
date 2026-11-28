// Render every sound effect, old and new, to WAV files and measure them, so they can be judged by numbers
// as well as by ear. Needs the dev server (npm run dev) for the sound check page.
//
//   node tools/sound/render.mjs <out dir> [--url http://localhost:5173/sound-check.html] [--pitch 1]
//
// Per cue: length (s, until it falls below -60 dBFS), peak (dBFS), RMS over that length (dBFS), the loudest
// 50 ms (dBFS, closer to how loud a short cue seems), spectral centroid (Hz), and the share of its energy
// above 4 kHz and below 200 Hz.
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { chromium } from '@playwright/test';

const args = process.argv.slice(2);
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const out = resolve(args.find((a, i) => !a.startsWith('--') && !(i > 0 && args[i - 1].startsWith('--'))) || 'sound-renders');
const url = opt('url', 'http://localhost:5173/sound-check.html');
const pitch = Number(opt('pitch', '1'));
mkdirSync(out, { recursive: true });

const db = (x) => (x > 0 ? 20 * Math.log10(x) : -Infinity);
const fmt = (x, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-inf');

function wav(channels, sr) {
  const n = channels[0].length, ch = channels.length;
  const b = Buffer.alloc(44 + n * ch * 2);
  b.write('RIFF', 0); b.writeUInt32LE(36 + n * ch * 2, 4); b.write('WAVE', 8);
  b.write('fmt ', 12); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(ch, 22);
  b.writeUInt32LE(sr, 24); b.writeUInt32LE(sr * ch * 2, 28); b.writeUInt16LE(ch * 2, 32); b.writeUInt16LE(16, 34);
  b.write('data', 36); b.writeUInt32LE(n * ch * 2, 40);
  for (let i = 0; i < n; i++) for (let c = 0; c < ch; c++) b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, channels[c][i])) * 32767), 44 + (i * ch + c) * 2);
  return b;
}

/** In-place radix-2 FFT of (re, im). */
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const ar = re[i + k + len / 2], ai = im[i + k + len / 2];
        const xr = ar * wr - ai * wi, xi = ar * wi + ai * wr;
        re[i + k + len / 2] = re[i + k] - xr; im[i + k + len / 2] = im[i + k] - xi;
        re[i + k] += xr; im[i + k] += xi;
      }
    }
  }
}

function measure([l, r], sr) {
  const n = l.length;
  let peak = 0, last = 0;
  for (let i = 0; i < n; i++) { const a = Math.max(Math.abs(l[i]), Math.abs(r[i])); if (a > peak) peak = a; if (a > 0.001) last = i; }
  const end = last + 1;
  let sum = 0;
  for (let i = 0; i < end; i++) sum += (l[i] * l[i] + r[i] * r[i]) / 2;
  const rms = Math.sqrt(sum / Math.max(1, end));
  const win = Math.round(sr * 0.05);
  let best = 0;
  for (let i = 0; i + win <= end; i += Math.round(win / 4)) {
    let s = 0; for (let k = i; k < i + win; k++) s += (l[k] * l[k] + r[k] * r[k]) / 2;
    best = Math.max(best, s / win);
  }
  // the spectrum, summed over the sound's length (Hann windows of 4096, half overlapping)
  const N = 4096, power = new Float64Array(N / 2);
  for (let i = 0; i + N <= Math.max(end, N); i += N / 2) {
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let k = 0; k < N; k++) { const x = ((l[i + k] ?? 0) + (r[i + k] ?? 0)) / 2; re[k] = x * (0.5 - 0.5 * Math.cos((2 * Math.PI * k) / (N - 1))); }
    fft(re, im);
    for (let k = 0; k < N / 2; k++) power[k] += re[k] * re[k] + im[k] * im[k];
  }
  let tot = 0, wsum = 0, hi = 0, lo = 0;
  for (let k = 1; k < N / 2; k++) {
    const f = (k * sr) / N, p = power[k];
    tot += p; wsum += f * p; if (f > 4000) hi += p; if (f < 200) lo += p;
  }
  return { len: end / sr, peak: db(peak), rms: db(rms), loud: db(Math.sqrt(best)), centroid: tot ? wsum / tot : 0, hi: tot ? hi / tot : 0, lo: tot ? lo / tot : 0 };
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  try { await page.goto(url, { waitUntil: 'load', timeout: 15000 }); } catch {
    console.error(`Could not open ${url}: is the dev server running (npm run dev)?`); process.exit(2);
  }
  await page.waitForFunction(() => !!window.__soundcheck, null, { timeout: 15000 });
  const cues = await page.evaluate(() => window.__soundcheck.cues);
  const rows = [];
  for (const cue of cues) {
    for (const which of ['old', 'new']) {
      const { sampleRate, channels } = await page.evaluate(([w, c, p]) => window.__soundcheck.render(w, c, p), [which, cue, pitch]);
      const data = channels.map((s) => { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); });
      writeFileSync(join(out, `${cue}-${which}.wav`), wav(data, sampleRate));
      rows.push({ cue, which, ...measure(data, sampleRate) });
    }
  }
  const head = ['cue', 'which', 'len s', 'peak dBFS', 'RMS dBFS', 'loudest 50ms', 'centroid Hz', '>4k %', '<200 %'];
  const table = [head, ...rows.map((r) => [r.cue, r.which, fmt(r.len, 2), fmt(r.peak), fmt(r.rms), fmt(r.loud), fmt(r.centroid, 0), fmt(r.hi * 100), fmt(r.lo * 100)])];
  const w = head.map((_, i) => Math.max(...table.map((row) => String(row[i]).length)));
  for (const row of table) console.log(row.map((c, i) => String(c).padStart(w[i])).join('  '));
  writeFileSync(join(out, 'measurements.json'), JSON.stringify(rows, null, 1));
  console.log(`\nWAVs and measurements.json in ${out}`);
} finally {
  await browser.close();
}
