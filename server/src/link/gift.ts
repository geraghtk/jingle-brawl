// Reading a gift from a shop's page, for a video-call night (core/pledge.ts): a player pastes a link, and the
// room server reads the page's own title, picture and description. The fetching is fetch.ts (every safeguard is
// there); the reading of the page is Metascraper. What comes back is only ever offered to that player to check
// and change: nothing is stored here, the link itself is not kept, and no phone ever contacts the shop (the
// picture is fetched here and handed over as data, for the phone to shrink like a photo it took).
import { guardedGet, LinkRefused } from './fetch';
import type { FetchDeps } from './fetch';

export interface GiftLink { name: string; about?: string; image?: string }
export type GiftLinkResult = ({ ok: true } & GiftLink) | { ok: false; error: string };
export type GiftLinkReader = (url: string) => Promise<GiftLinkResult>;

// (a big shop's product page runs to several megabytes: it is read up to the limit and what was read is used)
const PAGE = { maxBytes: 6_000_000, timeoutMs: 15_000, accept: /^(text\/html|application\/xhtml\+xml)$/, truncate: true };
const PICTURE = { maxBytes: 3_000_000, timeoutMs: 6000, accept: /^image\/(jpeg|png|webp)$/ };
export const LINK_NAME_MAX = 120, LINK_ABOUT_MAX = 200;

/** Text from a page, as plain text: no markup, one line, capped. */
export const plain = (v: unknown, max: number) => (typeof v === 'string' ? v.replace(/<[^>]*>/g, ' ').replace(/[<>]/g, '').replace(/\s+/g, ' ').trim().slice(0, max).trim() : '');

/** A page's description as a line about the gift: without the title it starts by repeating, and without the shop's
 *  own name tacked on the end ("... - Shop.com"). */
export function aboutFrom(description: string, title: string): string {
  let d = description;
  if (title && d.toLowerCase().startsWith(title.toLowerCase())) d = d.slice(title.length);
  d = d.replace(/^[\s|,:;.\-]+/, '').replace(/\s[|\-]\s[^|\-]{2,40}\.[a-z]{2,}(\.[a-z]{2})?$/i, '').trim();
  return d.slice(0, LINK_ABOUT_MAX).trim();
}

type Scraper = (o: { html: string; url: string }) => Promise<{ title?: string | null; description?: string | null; image?: string | null }>;
let scraper: Promise<Scraper> | null = null;
/** Metascraper, made once, when the first link is read (a server that never reads a link never loads it). */
function metascraper(): Promise<Scraper> {
  scraper ??= (async () => {
    const [m, title, image, description, amazon] = await Promise.all([
      import('metascraper'), import('metascraper-title'), import('metascraper-image'), import('metascraper-description'), import('metascraper-amazon'),
    ]);
    // (a shop's own rules go first, so its page title is the product's name and not the shop's)
    return (m.default as unknown as (rules: unknown[]) => Scraper)([amazon.default(), title.default(), image.default(), description.default()]);
  })();
  return scraper;
}

/** What a page says the gift is. `parse` is Metascraper unless a test gives its own. */
export async function readGiftLink(url: string, deps: FetchDeps = {}, parse?: Scraper): Promise<GiftLinkResult> {
  try {
    const page = await guardedGet(url, PAGE, deps);
    const meta = await (parse || await metascraper())({ html: page.body.toString('utf8'), url: page.url });
    const name = plain(meta.title, LINK_NAME_MAX);
    if (!name) return { ok: false, error: 'That page does not say what it is selling' };
    const about = aboutFrom(plain(meta.description, 600), name);
    const out: GiftLink = { name, ...(about ? { about } : {}) };
    if (typeof meta.image === 'string' && meta.image) {
      // the picture is fetched the same guarded way; a gift with no picture is still a gift
      try {
        const pic = await guardedGet(meta.image, PICTURE, deps);
        out.image = `data:${pic.type};base64,${pic.body.toString('base64')}`;
      } catch { /* no picture */ }
    }
    return { ok: true, ...out };
  } catch (e) {
    return { ok: false, error: e instanceof LinkRefused ? e.message : 'That page could not be read' };
  }
}

/** Tests (JB_FAKE_LINKS=1): no network. One address is a gift with a picture, one a shop that says no. */
export const FAKE_GIFT_LINK = 'https://shop.test/fuzzy-socks', FAKE_BLOCKED_LINK = 'https://shop.test/blocked';
const FAKE_PICTURE = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEUlEQVR4nGOQW1CBFTEMLQkAMgpNgZLnLu0AAAAASUVORK5CYII=';
export const fakeGiftLinks: GiftLinkReader = async (url) => (url.trim() === FAKE_GIFT_LINK ? { ok: true, name: 'Fuzzy Socks, 3 pairs', about: 'Warm. Loud. Yours.', image: FAKE_PICTURE }
  : url.trim() === FAKE_BLOCKED_LINK ? { ok: false, error: 'That shop would not let us read its page' } : { ok: false, error: 'That page could not be read' });

/** The reader this server uses. */
export const giftLinkReader = (env: NodeJS.ProcessEnv = process.env): GiftLinkReader => (env.JB_FAKE_LINKS === '1' ? fakeGiftLinks : (url) => readGiftLink(url));
