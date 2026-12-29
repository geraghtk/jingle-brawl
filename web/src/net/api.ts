// The room server's HTTP side: make a room (the host), look at one and join it (a phone).
import type { Settings } from '../core/types';
import type { CreateRoomRes, JoinReq, JoinRes, JoinTaken, LobbyRes } from './protocol';

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { ...init, headers: { 'Content-Type': 'application/json' } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((body as { error?: string }).error || `HTTP ${res.status}`);
  return body as T;
}

export const createRoom = (settings: Settings) => call<CreateRoomRes>('/api/rooms', { method: 'POST', body: JSON.stringify({ settings }) });
export const createPractice = (cup = false) => call<{ code: string }>('/api/rooms', { method: 'POST', body: JSON.stringify({ practice: true, cup }) });
export const pairPractice = (code: string, name?: string) => call<JoinRes>(`/api/rooms/${encodeURIComponent(code)}/pair`, { method: 'POST', body: JSON.stringify({ name }) });
export const lobby = (room: string) => call<LobbyRes>(`/api/rooms/${encodeURIComponent(room)}/lobby`);
/** This machine's Wi-Fi addresses (so the TV can show phones a link that reaches it), and the AI critics this server
 *  offers beyond the fixed list (its operator's own endpoint, by name). */
export const serverInfo = () => call<{ ips: string[]; critics?: { custom?: import('../core/critics').CustomCritic; local?: true } }>('/api/info');
/** Join a room. A name already seated in its lobby comes back as `JoinTaken` (nothing has happened): the phone asks
 *  "is that you?" and joins again with `again` or `another`. */
export async function joinRoom(room: string, req: JoinReq): Promise<JoinRes | JoinTaken> {
  const res = await fetch(`/api/rooms/${encodeURIComponent(room)}/join`, { method: 'POST', body: JSON.stringify(req), headers: { 'Content-Type': 'application/json' } });
  const body = await res.json().catch(() => ({}));
  if (res.status === 409 && (body as JoinTaken).taken === true) return body as JoinTaken;
  if (!res.ok) throw new Error((body as { error?: string }).error || `HTTP ${res.status}`);
  return body as JoinRes;
}
/** Is this key good for this critic? The room server asks the provider once and keeps nothing. */
export type KeyCheck = { ok: true } | { ok: false; refused: boolean; error: string };
export const checkCriticKey = (backend: string, key: string) => call<KeyCheck>('/api/critic-check', { method: 'POST', body: JSON.stringify({ backend, key }) });
export const checkVoiceKey = (voice: string, key: string) => call<KeyCheck>('/api/voice-check', { method: 'POST', body: JSON.stringify({ voice, key }) });
/** A video-call night: ask the room server to read a gift from a shop's page (the phone never contacts the shop). */
export type GiftLinkRes = { ok: true; name: string; about?: string; image?: string } | { ok: false; error: string };
export const readGiftLink = (room: string, token: string, url: string) =>
  call<GiftLinkRes>(`/api/rooms/${encodeURIComponent(room)}/gift-link`, { method: 'POST', body: JSON.stringify({ token, url }) });
