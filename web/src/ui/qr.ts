// A QR code for an address, as the library's own SVG drawing (no user text goes into it).
import { useMemo } from 'react';
import qrcode from 'qrcode-generator';

export function qrSvg(url: string, { cellSize = 4, margin = 2 }: { cellSize?: number; margin?: number } = {}): string {
  const qr = qrcode(0, 'M');
  qr.addData(url);
  qr.make();
  return qr.createSvgTag({ cellSize, margin, scalable: true });
}

export function useQrSvg(url: string, opts: { cellSize?: number; margin?: number } = {}): string {
  const { cellSize = 4, margin = 2 } = opts;
  return useMemo(() => qrSvg(url, { cellSize, margin }), [url, cellSize, margin]);
}
