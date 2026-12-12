#!/usr/bin/env node
// Turns raw library sounds into the short cues the game ships: trims the silence, makes it mono, sets one
// loudness for all, fades the tail, encodes MP3 at 96 kbps, and reports length, peak and loudness.
//
//   node tools/sound/import.mjs <list.json> [--out web/public/sfx/takes]
//
// The list is the takes to make, each { "moment": "knockout.hit", "take": "a", "src": "C:/…/Punch 03.wav",
// "start": 0.1, "length": 0.8, "from": "Gamemaster Audio Pro Sound Collection", "licence": "Gamemaster Audio" }
// (start and length optional, in seconds). It writes <out>/<moment with - for .>-<take>.mp3 and
// <out>/takes.json, which the sound-check page plays side by side with today's sound for each moment.
// The raw libraries stay outside the repo; only the encoded cues are ever served (and only the picked ones
// are committed: takes/ is ignored).
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join, resolve } from 'node:path';

/** The loudness every cue is set to (RMS, dBFS) unless its peak would pass PEAK first. */
export const TARGET_RMS = -20;
export const PEAK = -1.5;
export const MAX_SECONDS = 2;
export const FADE_S = 0.03;

const args = process.argv.slice(2);
const listPath = args.find((a) => !a.startsWith('--'));
const outIdx = args.indexOf('--out');
const out = resolve(outIdx >= 0 ? args[outIdx + 1] : 'web/public/sfx/takes');
if (!listPath) { console.error('usage: node tools/sound/import.mjs <list.json> [--out dir]'); process.exit(2); }

const ff = (a) => execFileSync('ffmpeg', ['-hide_banner', '-nostdin', '-y', ...a], { stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 64 << 20 });
const ffErr = (a) => String(spawnSync('ffmpeg', ['-hide_banner', '-nostdin', ...a], { maxBuffer: 64 << 20 }).stderr ?? '');

/** Peak and RMS (dBFS) and length (s) of a filter chain's output. */
function measure(src, chain) {
  const txt = ffErr(['-i', src, '-af', `${chain},astats=metadata=0:reset=0`, '-f', 'null', '-']);
  const overall = txt.slice(txt.lastIndexOf('Overall'));
  const num = (re) => { const m = overall.match(re); return m ? Number(m[1]) : NaN; };
  const dur = txt.match(/time=(\d+):(\d+):([\d.]+)/g)?.at(-1)?.match(/time=(\d+):(\d+):([\d.]+)/);
  return { peak: num(/Peak level dB:\s*(-?[\d.inf]+)/), rms: num(/RMS level dB:\s*(-?[\d.inf]+)/), seconds: dur ? Number(dur[1]) * 3600 + Number(dur[2]) * 60 + Number(dur[3]) : NaN };
}

const list = JSON.parse(readFileSync(listPath, 'utf8'));
mkdirSync(out, { recursive: true });
const made = [];
for (const t of list) {
  const name = `${t.moment.replace(/\./g, '-').replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}-${t.take}.mp3`;
  if (!existsSync(t.src)) { console.error(`missing: ${t.src}`); continue; }
  const cut = [
    t.start != null ? `atrim=start=${t.start},asetpts=PTS-STARTPTS` : null,
    'pan=mono|c0=0.5*c0+0.5*c1',
    // the lead-in silence goes first (relative to its own peak), then the cue is cut to length
    'silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.005',
    `atrim=duration=${Math.min(t.length ?? MAX_SECONDS, MAX_SECONDS)},asetpts=PTS-STARTPTS`,
    'areverse,silenceremove=start_periods=1:start_threshold=-55dB,areverse',
  ].filter(Boolean).join(',');
  // a mono source has no c1: fall back to taking it as it is
  let chain = cut;
  let m = measure(t.src, chain);
  if (!Number.isFinite(m.peak)) { chain = cut.replace('pan=mono|c0=0.5*c0+0.5*c1', 'aformat=channel_layouts=mono'); m = measure(t.src, chain); }
  const gain = Math.min(TARGET_RMS - m.rms, PEAK - m.peak);
  const len = Math.min(m.seconds, t.length ?? MAX_SECONDS);
  const fade = `afade=t=out:st=${Math.max(0, len - FADE_S).toFixed(3)}:d=${FADE_S}`;
  const final = `${chain},volume=${gain.toFixed(2)}dB,${fade}`;
  ff(['-i', t.src, '-af', final, '-ac', '1', '-ar', '44100', '-c:a', 'libmp3lame', '-b:a', '96k', join(out, name)]);
  const after = measure(join(out, name), 'anull');
  made.push({ moment: t.moment, take: t.take, file: `takes/${name}`, from: t.from ?? '', licence: t.licence ?? '', src: t.src, seconds: +after.seconds.toFixed(2), peak: +after.peak.toFixed(1), rms: +after.rms.toFixed(1) });
  console.log(`${t.moment.padEnd(24)} ${t.take}  ${after.seconds.toFixed(2)} s  peak ${after.peak.toFixed(1)}  rms ${after.rms.toFixed(1)}  ${name}`);
}
const manifest = join(out, 'takes.json');
const before = existsSync(manifest) ? JSON.parse(readFileSync(manifest, 'utf8')) : [];
const key = (x) => `${x.moment}/${x.take}`;
const merged = [...before.filter((b) => !made.some((x) => key(x) === key(b))), ...made].sort((a, b) => key(a).localeCompare(key(b)));
writeFileSync(manifest, JSON.stringify(merged, null, 1));
console.log(`\n${made.length} takes made, ${merged.length} in ${manifest}`);
