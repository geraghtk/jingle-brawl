import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { messageOf, TEXT_MAX } from './contact';

describe('the contact form', () => {
  it('sends the kind and the tidied message, and an address only when one was given', () => {
    expect(messageOf({ kind: 'bug', text: '  It broke.  ', reply: '' })).toEqual({ body: { kind: 'bug', text: 'It broke.' } });
    expect(messageOf({ kind: 'idea', text: 'Hats', reply: ' a@b.co ' })).toEqual({ body: { kind: 'idea', text: 'Hats', reply: 'a@b.co' } });
    expect(messageOf({ text: 'Hi', website: 'filled' })).toEqual({ body: { kind: 'other', text: 'Hi', website: 'filled' } });
  });
  it('says what is wrong, and which box, before anything is sent', () => {
    expect(messageOf({ text: '   ' })).toEqual({ error: 'Write a message first.', field: 'text' });
    expect(messageOf({ text: 'x'.repeat(TEXT_MAX + 1) })).toMatchObject({ field: 'text' });
    expect(messageOf({ text: 'Hi', reply: 'not an address' })).toMatchObject({ field: 'reply' });
  });
  it('the page loads its script from a file, has the hidden field, and the same length limit as the script', () => {
    const html = readFileSync('web/contact.html', 'utf8');
    expect(html).toContain('<script type="module" src="/src/site/contact.ts"></script>');
    expect(html).toMatch(/<label class="cf-hp" aria-hidden="true">[\s\S]*?name="website"[^>]*tabindex="-1"/);
    expect(html).toContain(`maxlength="${TEXT_MAX}"`);
  });
});
