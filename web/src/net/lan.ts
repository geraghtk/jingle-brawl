// The address phones should open. A host page on "localhost" is only reachable from this PC, so
// the TV's join link and QR code use this machine's Wi-Fi address instead (same port).
import { useEffect, useState } from 'react';
import { serverInfo } from './api';

const LOCAL = ['localhost', '127.0.0.1', '[::1]'];

export function useJoinOrigin(): () => string {
  const [ip, setIp] = useState<string | null>(null);
  useEffect(() => {
    if (!LOCAL.includes(location.hostname)) return;
    serverInfo().then((i) => setIp(i.ips.find((a) => a.startsWith('192.168.') || a.startsWith('10.')) || i.ips[0] || null)).catch(() => {});
  }, []);
  return () => (ip ? `${location.protocol}//${ip}${location.port ? `:${location.port}` : ''}` : location.origin);
}

/** The join page's path, from whichever page this is (the console's host.html or the TV's tv.html). */
export const joinPath = (pathname: string) => pathname.replace(/[^/]*$/, 'player.html');

/** The address phones open to join this room (this PC's Wi-Fi address when the page is on localhost). */
export function useJoinUrl(room: string): string {
  const joinOrigin = useJoinOrigin();
  return `${joinOrigin()}${joinPath(location.pathname)}?room=${room}`;
}

/** The shared screen's address for a room. `big`: for a screen seen through a video call, where a QR code cannot
 *  be scanned: its lobby shows the code and the address to type large (tv/App.tsx reads it back with `bigJoin`). */
export const sharedScreenUrl = (origin: string, room: string, big = false) => `${origin}/tv.html?room=${encodeURIComponent(room)}${big ? '&big=1' : ''}`;
export const bigJoin = (search: string) => new URLSearchParams(search).get('big') === '1';

/** What a guest types to join, without the scheme: the site's own short join page (served by the room server). */
export const typedJoinAddress = (origin: string) => `${origin.replace(/^https?:\/\//, '')}/join`;
