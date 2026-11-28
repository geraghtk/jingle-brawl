// Copy a line of text for the host to paste into a chat. The Clipboard API needs a secure page (https or
// localhost); a console on a plain Wi-Fi address falls back to the old copy command on a hidden field.
export async function copyText(text: string, doc: Document | undefined = typeof document === 'undefined' ? undefined : document): Promise<boolean> {
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard && (typeof window === 'undefined' || window.isSecureContext !== false)) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* refused: try the fallback */ }
  if (!doc) return false;
  const field = doc.createElement('textarea');
  field.value = text;
  field.setAttribute('readonly', '');
  field.style.position = 'fixed';
  field.style.opacity = '0';
  doc.body.appendChild(field);
  field.select();
  let ok = false;
  try { ok = doc.execCommand('copy'); } catch { ok = false; }
  field.remove();
  return ok;
}
