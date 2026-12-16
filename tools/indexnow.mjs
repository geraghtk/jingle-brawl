// Tells the search engines that take IndexNow (Bing and those that share its list) that the site's pages changed.
// Run after a deploy: node tools/indexnow.mjs   (sends the addresses in web/public/sitemap.xml, nothing else)
import { readFileSync, readdirSync } from 'node:fs';

const HOST = 'yuleduel.com';
const pub = new URL('../web/public/', import.meta.url);
// The key is the name of the one 32-character .txt file at the site's root, which holds the same key.
const keyFile = readdirSync(pub).find((f) => /^[0-9a-f]{32}\.txt$/.test(f));
if (!keyFile) throw new Error('no IndexNow key file in web/public');
const key = keyFile.slice(0, -4);
const urlList = [...readFileSync(new URL('sitemap.xml', pub), 'utf8').matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
const res = await fetch('https://api.indexnow.org/indexnow', {
  method: 'POST',
  headers: { 'content-type': 'application/json; charset=utf-8' },
  body: JSON.stringify({ host: HOST, key, keyLocation: `https://${HOST}/${keyFile}`, urlList }),
});
console.log(`IndexNow: ${urlList.length} addresses sent, answer ${res.status}`);
if (!res.ok && res.status !== 202) process.exitCode = 1;
