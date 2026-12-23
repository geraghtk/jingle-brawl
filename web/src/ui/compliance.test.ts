// What the site keeps and who it talks to, held to what the privacy page says (web/public/privacy.html):
//   no cookies are ever written; no page, stylesheet or script asks another site for anything; every key the app
//   keeps in browser storage is on a known list and the privacy page says what it is for; and the AI critic is never
//   handed a player's name (that one is checked in a room, where the critic is called: see the last block).
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, resolve, sep } from 'node:path';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(__dirname, '../../..');
const rel = (p: string) => relative(ROOT, p).split(sep).join('/');

/** Every file under `dir` (relative to the repo) whose name matches, tests left out. */
function files(dir: string, match: RegExp): string[] {
  const abs = join(ROOT, dir);
  return readdirSync(abs).flatMap((f) => {
    const p = join(abs, f);
    if (statSync(p).isDirectory()) return f === 'node_modules' ? [] : files(rel(p), match);
    return match.test(f) && !/\.test\.tsx?$/.test(f) ? [rel(p)] : [];
  });
}
const read = (f: string) => readFileSync(join(ROOT, f), 'utf8');
/** Drop comments, which may cite a web address (a licence, an API's docs) without the page ever asking it. */
function code(src: string, file: string): string {
  let s = src;
  if (file.endsWith('.html')) s = s.replace(/<!--[\s\S]*?-->/g, '');
  s = s.replace(/\/\*[\s\S]*?\*\//g, '');
  if (!file.endsWith('.css') && !file.endsWith('.html')) s = s.replace(/(^|[^:\\'"`])\/\/.*$/gm, '$1');
  return s;
}

const PAGES = [...files('web', /^[^/]+\.html$/).filter((f) => !f.includes('/', 4)), ...files('web/public', /\.(html|css)$/)];
const APP = files('web/src', /\.(tsx?|css)$/);
const SERVER = files('server/src', /\.ts$/);

describe('no cookies', () => {
  const all = [...PAGES, ...APP, ...SERVER];
  it('scans the pages, the app and the server', () => {
    expect(all).toContain('web/index.html');
    expect(all).toContain('web/public/privacy.html');
    expect(all).toContain('server/src/node/http.ts');
    expect(all).toContain('web/src/player/session.ts');
  });
  it.each(all)('%s writes no cookie', (file) => {
    expect(code(read(file), file)).not.toMatch(/document\s*\.\s*cookie\s*=|set-cookie|cookieStore/i);
  });
});

// Addresses on this list are not requests to another site, so they may appear in shipped code.
const NOT_A_REQUEST = new Set([
  'localhost', '127.0.0.1', '0.0.0.0',   // this machine: the dev server and the simulator's own pages
  'www.w3.org',                          // the SVG and XML namespaces: names, never fetched
  'yuleduel.com',                        // the site's own address, in its canonical links and link previews (web/src/site/seo.test.ts)
  'www.amazon.com',                      // where to buy a party tested game's props (Setup): a link the host may follow in a new tab, never fetched
  'schema.org',                          // the vocabulary of the landing page's structured data: a name, never fetched
]);

/** An address another site would be asked: http(s)://host, or a protocol-relative //host in a url(), src or href. */
const ORIGIN = /(?:https?:\/\/|url\(\s*['"]?\/\/|(?:src|href)=['"]\/\/)([a-z0-9.-]+\.[a-z]{2,}|localhost|\d+\.\d+\.\d+\.\d+)(?::\d+)?/gi;

describe('nothing is fetched from another site', () => {
  const scanned = [...PAGES, ...APP];
  it('scans every page and stylesheet, and the app', () => {
    for (const f of ['web/index.html', 'web/host.html', 'web/public/pages.css', 'web/public/rules.html', 'web/src/ui/notice.css', 'web/src/site/notice.ts']) expect(scanned).toContain(f);
  });
  const others = (s: string) => [...s.matchAll(ORIGIN)].map((m) => m[1].toLowerCase()).filter((h) => !NOT_A_REQUEST.has(h));
  it.each(scanned)('%s names no other origin', (file) => {
    expect(others(code(read(file), file))).toEqual([]);
  });
  it('the check sees a third-party address and lets the allowed ones through', () => {
    const hits = others;
    expect(hits('<link href="https://fonts.googleapis.com/css2">')).toEqual(['fonts.googleapis.com']);
    expect(hits("@import url(//cdn.example.com/x.css);")).toEqual(['cdn.example.com']);
    expect(hits('<script src="//cdn.example.com/a.js">')).toEqual(['cdn.example.com']);
    expect(hits("fetch('http://localhost:5173/x')")).toEqual([]);
    expect(code('a(); // see https://example.com', 'x.ts')).not.toContain('example.com');
  });
});

// Every key the app keeps in a browser's storage, and the files that keep them. A new key, or a new file that
// touches storage, fails here until it is listed, and the privacy page lists it too (`data-storage="<key>"` on the
// line that says what it is for). Keys are as written in the code; a test tab (?testId=N, net/storage.ts) adds a
// suffix to the player's keys, which is only ever the developer's own browser.
const STORAGE: Record<string, string[]> = {
  'web/src/player/session.ts': ['jingleBrawl_player_room', 'jingleBrawl_player_id', 'jingleBrawl_player_name', 'jingleBrawl_player_token'],
  'web/src/net/seats.ts': ['jingleBrawl_host_room', 'jingleBrawl_host_token'],
  'web/src/net/storage.ts': [],                              // (the testId suffix: no key of its own)
  'web/src/player/SeatTabs.tsx': ['jb_seat_tab'],
  'web/src/ui/sound.ts': ['jb_muted'],
  'web/src/soundcheck/oldSound.ts': ['jb_muted'],            // (the developers' sound-check page: the same switch)
  'web/src/ui/music.ts': ['jb_music'],
  'web/src/ui/noticeStore.ts': ['jb_notice'],
  'web/src/practice/main.tsx': ['jb_practice_seat_'],        // (Try a Duel: one per practice code, the code follows the name)
};
const ALLOWED = [...new Set(Object.values(STORAGE).flat())];

describe('browser storage: only the keys the privacy page describes', () => {
  it('every file that touches localStorage or sessionStorage is on the list', () => {
    const touching = APP.filter((f) => f.endsWith('.ts') || f.endsWith('.tsx')).filter((f) => /\b(localStorage|sessionStorage|indexedDB)\b/.test(code(read(f), f)));
    expect(touching.sort()).toEqual(Object.keys(STORAGE).filter((f) => f !== 'web/src/net/storage.ts').sort());
  });
  it.each(Object.entries(STORAGE))('%s keeps exactly its listed keys', (file, keys) => {
    const src = code(read(file), file);
    const found = [...new Set([...src.matchAll(/['"`]((?:jb_|jingleBrawl_)[A-Za-z0-9_]+)['"`]/g)].map((m) => m[1]))];
    expect(found.sort()).toEqual([...keys].sort());
    // a key spelled any other way (a bare literal handed to getItem / setItem) would not be seen above
    expect(src).not.toMatch(/(?:get|set|remove)Item\(\s*['"`](?!(?:jb_|jingleBrawl_))/);
  });
  it('the privacy page says what each key is for, and lists no key the app does not keep', () => {
    const html = read('web/public/privacy.html');
    const documented = [...html.matchAll(/data-storage="([^"]+)"/g)].flatMap((m) => m[1].split(/\s+/));
    for (const key of ALLOWED) expect(documented, key).toContain(key);
    for (const key of documented) expect(ALLOWED, key).toContain(key);
  });
});

describe('the AI critic is never handed a name', () => {
  it('is checked where the critic is called: the room hands it stand-ins, and the verdict gets the names back', () => {
    // server/src/room/critic-room.test.ts: "no player name reaches the critic; the verdict on the screens carries the real names"
    const room = read('server/src/room/critic-room.test.ts');
    expect(room).toContain('no player name reaches the critic');
    const actor = read('server/src/room/actor.ts');
    // the judge is given only a drawing, the prompt and whether it is a photo of paper; the verdict only the stand-ins
    expect(actor).toMatch(/critic\.c\.judge\(img, mg\.prompt, !!mg\.paper\)/);
    expect(actor).toMatch(/critic\.c\.verdict\(mg\.prompt, aliases\[top\], mg\.participants\.map\(\(p\) => \(\{ name: aliases\[p\]/);
  });

  it('every critic builds its request from only what it is handed: the drawing and the prompt, the stand-ins for the verdict', () => {
    const src = read('server/src/critic/critic.ts');
    const judges = [...src.matchAll(/async judge\(image, prompt, paper\) \{([\s\S]*?)\n {4}\},/g)].map((m) => m[1]);
    const verdicts = [...src.matchAll(/async verdict\(prompt, winner, entries\) \{([\s\S]*?)\n {4}\},/g)].map((m) => m[1]);
    // the OpenAI-compatible adapter (OpenAI, OpenRouter, Groq, Together AI, Mistral AI, an operator's endpoint), Anthropic, Gemini, the local critic
    expect(judges.length).toBe(4);
    expect(verdicts.length).toBe(4);
    for (const j of judges.slice(0, 3)) expect(j).toContain('critiquePrompt(prompt, paper)');
    for (const v of verdicts.slice(0, 3)) expect(v).toContain('verdictPrompt(prompt, winner, entries)');
    // nothing about the game reaches a critic module: it never sees players, the room or its settings
    for (const f of ['server/src/critic/critic.ts', 'server/src/critic/providers.ts']) expect(code(read(f), f)).not.toMatch(/\bplayers\b|\bgame\.|settings/);
  });

  it("the browser never calls an AI provider: no page or app file names a critic's address", () => {
    const hosts = [...read('server/src/critic/providers.ts').matchAll(/baseUrl: 'https:\/\/([^/']+)/g)].map((m) => m[1]);
    expect(hosts.length).toBeGreaterThanOrEqual(7);
    for (const file of [...PAGES, ...APP]) for (const h of hosts) expect(read(file), `${file}: ${h}`).not.toContain(h);
  });
});
