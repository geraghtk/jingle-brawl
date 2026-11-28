// The landing page's two bits of motion that need a script (site.css has the rest). Without JS the page is the
// same, only still: the step pictures are simply there and the games' rail scrolls with a finger, a wheel or the
// keyboard.
//   - each "How a night works" picture lands as it comes into view (.hm-js on <html>, .is-in on the picture);
//   - the games' rail gets a previous / next pair that scrolls it a card or so at a time;
//   - the top bar's brand stays out of the way while the hero's logo is in view, and fades in once it has
//     scrolled away, so the first screen has one logo, not two (without JS the bar shows the wordmark alone).

export function revealSteps(doc: Document = document): void {
  const arts = [...doc.querySelectorAll<HTMLElement>('.hm-art')];
  if (!arts.length || typeof IntersectionObserver === 'undefined') return;
  doc.documentElement.classList.add('hm-js');
  const seen = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add('is-in');
      seen.unobserve(e.target);
    }
  }, { rootMargin: '0px 0px -12% 0px', threshold: 0.2 });
  for (const a of arts) seen.observe(a);
}

export function railArrows(doc: Document = document): void {
  const rail = doc.querySelector<HTMLElement>('#hm-rail');
  const nav = doc.querySelector<HTMLElement>('.hm-rail-nav');
  if (!rail || !nav) return;
  const [back, more] = [...nav.querySelectorAll<HTMLButtonElement>('.hm-arrow')];
  if (!back || !more) return;
  const step = () => {
    const card = rail.querySelector('li');
    const w = card ? card.getBoundingClientRect().width + 18 : 280;
    return Math.max(w, Math.floor(rail.clientWidth / w) * w);
  };
  const sync = () => {
    const end = rail.scrollWidth - rail.clientWidth;
    nav.hidden = end <= 2;
    back.disabled = rail.scrollLeft <= 2;
    more.disabled = rail.scrollLeft >= end - 2;
    rail.classList.toggle('has-more', !more.disabled);
  };
  for (const b of [back, more]) {
    b.addEventListener('click', () => rail.scrollBy({ left: Number(b.dataset.dir) * step(), behavior: 'smooth' }));
  }
  rail.addEventListener('scroll', sync, { passive: true });
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(sync).observe(rail);
  sync();
}

type Observer = new (cb: IntersectionObserverCallback, opts?: IntersectionObserverInit) => Pick<IntersectionObserver, 'observe'>;

export function brandBar(doc: Document = document, IO: Observer | undefined = globalThis.IntersectionObserver): void {
  const logo = doc.querySelector<HTMLElement>('.hm-logo');
  const bar = doc.querySelector<HTMLElement>('.hm-bar');
  if (!logo || !bar || !IO) return;
  doc.documentElement.classList.add('hm-js-brand');
  const io = new IO((entries) => {
    for (const e of entries) bar.classList.toggle('hm-brand-on', !e.isIntersecting);
  }, { rootMargin: '-64px 0px 0px 0px' });
  io.observe(logo);
}
