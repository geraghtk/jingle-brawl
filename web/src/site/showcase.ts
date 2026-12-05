// The landing page's two bits of motion that need a script (site.css has the rest). Without JS the page is the
// same, only still: the step pictures are simply there and the games' rail scrolls with a finger, a wheel or the
// keyboard.
//   - each step's picture lands the moment any of it comes into view (.hm-js on <html>, .is-in on the picture):
//     a tall screen shows the top of the next card, and a card on screen must never be an empty frame;
//   - the games' rail gets a previous / next pair that scrolls it a card or so at a time;
//   - the top bar's brand stays out of the way while the hero's logo is in view, and fades in once it has
//     scrolled away, so the first screen has one logo, not two (without JS the bar shows the wordmark alone).

/** When a step's picture fills in: as soon as any of it is on screen (no part held back below the fold). */
export const REVEAL: IntersectionObserverInit = { rootMargin: '0px', threshold: 0 };

export function revealSteps(doc: Document = document, IO: typeof IntersectionObserver | undefined = globalThis.IntersectionObserver): void {
  const arts = [...doc.querySelectorAll<HTMLElement>('.hm-art')];
  if (!arts.length || typeof IO === 'undefined') return;
  doc.documentElement.classList.add('hm-js');
  const seen = new IO((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add('is-in');
      seen.unobserve(e.target);
    }
  }, REVEAL);
  for (const a of arts) seen.observe(a);
}

type Observer = new (cb: IntersectionObserverCallback, opts?: IntersectionObserverInit) => Pick<IntersectionObserver, 'observe'>;

/** The top bar is tall with the full logo while the page is at its top, and slim (.hm-small: the small mark and
 *  the wordmark) once it has scrolled. A marker at the top of the page says which; no scroll listener. */
export function brandBar(doc: Document = document, IO: Observer | undefined = globalThis.IntersectionObserver): void {
  const top = doc.querySelector<HTMLElement>('.hm-top');
  const bar = doc.querySelector<HTMLElement>('.hm-bar');
  if (!top || !bar || !IO) return;
  doc.documentElement.classList.add('hm-js-brand');
  const io = new IO((entries) => {
    for (const e of entries) bar.classList.toggle('hm-small', !e.isIntersecting);
  });
  io.observe(top);
}
