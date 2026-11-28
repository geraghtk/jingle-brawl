// The console's Copy link: the Clipboard API when the page may use it, else the old copy command.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { copyText } from './clipboard';

/** Just enough of a document for the fallback. */
function fakeDoc(copies: boolean) {
  const field = { value: '', style: {} as Record<string, string>, setAttribute: vi.fn(), select: vi.fn(), remove: vi.fn() };
  const doc = { createElement: vi.fn(() => field), body: { appendChild: vi.fn() }, execCommand: vi.fn(() => copies) };
  return { doc: doc as unknown as Document, field, execCommand: doc.execCommand };
}

describe('copying a link', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('uses the Clipboard API when there is one', async () => {
    const writeText = vi.fn(async () => {});
    vi.stubGlobal('navigator', { clipboard: { writeText } });
    const { doc, execCommand } = fakeDoc(true);
    expect(await copyText('https://x/tv.html?room=ABCD', doc)).toBe(true);
    expect(writeText).toHaveBeenCalledWith('https://x/tv.html?room=ABCD');
    expect(execCommand).not.toHaveBeenCalled();
  });

  it('falls back to the copy command when the API refuses (a page on a plain Wi-Fi address)', async () => {
    vi.stubGlobal('navigator', { clipboard: { writeText: vi.fn(async () => { throw new Error('not allowed'); }) } });
    const { doc, field, execCommand } = fakeDoc(true);
    expect(await copyText('ABCD', doc)).toBe(true);
    expect(field.value).toBe('ABCD');
    expect(execCommand).toHaveBeenCalledWith('copy');
    expect(field.remove).toHaveBeenCalled();
  });

  it('says so when nothing could copy', async () => {
    vi.stubGlobal('navigator', {});
    expect(await copyText('ABCD', fakeDoc(false).doc)).toBe(false);
    expect(await copyText('ABCD', undefined)).toBe(false);
  });
});
