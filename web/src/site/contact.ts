// The contact page's one script: the feedback form. It sends the message to this site's own server
// (POST /api/feedback), which keeps it for the person who runs the site; nothing goes to another company.
// The server checks the message again (it trusts no page); the checks here only save a round trip.

export const TEXT_MAX = 2000;
export interface Message { kind: string; text: string; reply?: string; website?: string }

/** What the form holds, ready to send, or what to tell the sender instead. */
export function messageOf(f: { kind?: string | null; text?: string | null; reply?: string | null; website?: string | null }): { body: Message } | { error: string; field: 'text' | 'reply' } {
  const text = (f.text || '').trim(), reply = (f.reply || '').trim();
  if (!text) return { error: 'Write a message first.', field: 'text' };
  if (text.length > TEXT_MAX) return { error: `That is a long one. Keep it under ${TEXT_MAX} characters.`, field: 'text' };
  if (reply && !/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(reply)) return { error: 'That email address does not look right. Fix it, or leave it empty.', field: 'reply' };
  return { body: { kind: f.kind || 'other', text, ...(reply ? { reply } : {}), ...(f.website ? { website: f.website } : {}) } };
}

export function wireContact(doc: Document = document, send: typeof fetch = fetch): void {
  const form = doc.querySelector<HTMLFormElement>('#contact-form');
  const note = doc.querySelector<HTMLElement>('#contact-note');
  const done = doc.querySelector<HTMLElement>('#contact-done');
  if (!form || !note || !done) return;
  const button = form.querySelector<HTMLButtonElement>('button[type="submit"]');
  const say = (text: string, bad = false) => { note.textContent = text; note.classList.toggle('bad', bad); };
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const data = new FormData(form);
    const get = (k: string) => { const v = data.get(k); return typeof v === 'string' ? v : ''; };
    const m = messageOf({ kind: get('kind'), text: get('text'), reply: get('reply'), website: get('website') });
    if ('error' in m) {
      say(m.error, true);
      form.querySelector<HTMLElement>(`[name="${m.field}"]`)?.focus();
      return;
    }
    if (button) button.disabled = true;
    say('Sending');
    try {
      const res = await send('/api/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(m.body) });
      if (res.ok) {
        form.hidden = true;
        done.hidden = false;
        done.querySelector<HTMLElement>('h3')?.focus();
        return;
      }
      const out = (await res.json().catch(() => null)) as { error?: string } | null;
      say(out?.error || 'That did not send. Try again in a moment, or use the email below.', true);
    } catch {
      say('That did not send. Check your connection and try again, or use the email below.', true);
    }
    if (button) button.disabled = false;
  });
}

if (typeof document !== 'undefined') wireContact();
