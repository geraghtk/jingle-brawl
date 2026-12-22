// AI Art Critic's judges as players and hosts read them: who each one is, and whether a drawing leaves the server
// for it. The one list of names: the room server (server/src/critic/providers.ts) adds the addresses and models to
// these ids and reads the company names from here, so a phone, the console and the server always agree.
// No web addresses here: the app never names another site (web/src/ui/compliance.test.ts).

/** How the server talks to it (server/src/critic/critic.ts has one adapter per kind). */
export type CriticKind = 'anthropic' | 'openai' | 'gemini' | 'openai-compatible' | 'local';

export interface CriticInfo {
  /** The company a drawing goes to, as a duellist is told: "An AI at <company> will look at your drawing". */
  company: string;
  /** Its name in Setup's list. */
  label: string;
  kind: CriticKind;
  /** Listed under "More services" in Setup. */
  more?: true;
  /** A service that hands the picture on to the model's own maker (a router), said plainly to the host and the duellists. */
  passesOn?: true;
  /** The host brings a key for it (the local critic and the operator's own endpoint need none). */
  takesKey: boolean;
  /** The key field's placeholder, and where to get a key, as a plain sentence (no link). */
  keyPlaceholder?: string;
  keyWhere?: string;
}

/** The operator's endpoint's name when JB_CRITIC_COMPAT_NAME is not set. */
export const CUSTOM_CRITIC_NAME = "this server's AI";

export const CRITICS = {
  anthropic: { company: 'Anthropic', label: 'Claude (Anthropic)', kind: 'anthropic', takesKey: true, keyPlaceholder: 'sk-ant-...',
    keyWhere: 'Make a key in the Claude Console (Anthropic), under API keys.' },
  openai: { company: 'OpenAI', label: 'OpenAI', kind: 'openai', takesKey: true, keyPlaceholder: 'sk-...',
    keyWhere: "Make a key in OpenAI's API platform, under API keys." },
  gemini: { company: 'Google', label: 'Google Gemini', kind: 'gemini', takesKey: true, keyPlaceholder: 'Gemini API key',
    keyWhere: 'Make a key in Google AI Studio, under Get API key.' },
  openrouter: { company: 'OpenRouter', label: 'OpenRouter', kind: 'openai-compatible', more: true, passesOn: true, takesKey: true, keyPlaceholder: 'sk-or-...',
    keyWhere: 'Make a key in your OpenRouter account, under Keys.' },
  groq: { company: 'Groq', label: 'Groq', kind: 'openai-compatible', more: true, takesKey: true, keyPlaceholder: 'gsk_...',
    keyWhere: 'Make a key in the GroqCloud console, under API Keys.' },
  together: { company: 'Together AI', label: 'Together AI', kind: 'openai-compatible', more: true, takesKey: true, keyPlaceholder: 'Together AI API key',
    keyWhere: 'Make a key in your Together AI account settings, under API Keys.' },
  mistral: { company: 'Mistral AI', label: 'Mistral AI', kind: 'openai-compatible', more: true, takesKey: true, keyPlaceholder: 'Mistral API key',
    keyWhere: "Make a key in Mistral AI's console (La Plateforme), under API Keys." },
  local: { company: 'this computer', label: 'The local critic on this PC (free)', kind: 'local', takesKey: false },
  /** The operator's own OpenAI-compatible address (server environment only; its name comes from the server, `CustomCritic`). */
  custom: { company: CUSTOM_CRITIC_NAME, label: "This server's own AI", kind: 'openai-compatible', takesKey: false },
} as const satisfies Record<string, CriticInfo>;

export type CriticId = keyof typeof CRITICS;
export const CRITIC_IDS = Object.keys(CRITICS) as CriticId[];
export const isCriticId = (v: unknown): v is CriticId => typeof v === 'string' && Object.prototype.hasOwnProperty.call(CRITICS, v);
/** The info for an id (CRITICS typed loosely, for the optional fields). */
export const criticInfo = (id: CriticId): CriticInfo => CRITICS[id];

/** The operator's own endpoint as the server describes it: written into a room's settings by the server when the
 *  room is made (never taken from a request), and offered to Setup by `/api/info`. `local`: its address is this
 *  machine, so nothing leaves the server and nobody is asked. */
export interface CustomCritic { name: string; local: boolean }

/** A setting's critic id (the old 'ollama' is the local critic), or null for none or an unknown one. */
export function criticIdOf(backend: unknown): CriticId | null {
  if (backend === 'ollama') return 'local';
  return isCriticId(backend) ? backend : null;
}

/** Does a drawing leave this server for this critic? Not for the local critic, nor for the operator's endpoint on
 *  this machine. An operator's endpoint the server has not described is treated as leaving (the safe side). */
export function criticLeaves(id: CriticId, custom?: CustomCritic | null): boolean {
  if (id === 'local') return false;
  if (id === 'custom') return !custom?.local;
  return true;
}

/** The name a player is told for where the drawing goes. */
export function criticCompanyName(id: CriticId, custom?: CustomCritic | null): string {
  return id === 'custom' ? (custom?.name || CUSTOM_CRITIC_NAME) : CRITICS[id].company;
}

/** "Google's", "Together AI's". */
export const possessive = (name: string) => (name.endsWith('s') ? `${name}'` : `${name}'s`);

/** Setup's sentence saying where the drawings go, for the critic picked. */
export function criticWhere(id: CriticId, custom?: CustomCritic | null): string {
  if (!criticLeaves(id, custom)) {
    return id === 'custom'
      ? `With ${criticCompanyName(id, custom)}, nothing leaves this server: the drawings are judged on the machine running the game.`
      : 'With the local critic, nothing leaves this computer: the drawings are judged on the PC running the game.';
  }
  const tail = "Players' names are not sent, and each duellist is asked on their phone first.";
  const company = criticCompanyName(id, custom);
  if (id === 'custom') return `In each AI Art Critic duel the two drawings and the drawing prompt are sent to ${company}, a service this server's operator set up, to be judged. ${tail}`;
  const via = criticInfo(id).passesOn ? `${company}, which passes them to the model's maker,` : company;
  return `In each AI Art Critic duel the two drawings and the drawing prompt are sent to ${via} to be judged, and handled under ${possessive(company)} own terms${criticInfo(id).passesOn ? " and the model maker's" : ''}. ${tail}`;
}

/** AI Art Critic is in the game, its judge takes a key, and the room has no working critic: the console says so
 *  before the start (a key is never saved, so a room that was put away has forgotten it). */
export function needsCriticKey(appGames: readonly string[], backend: unknown, ready: boolean | undefined): boolean {
  const id = criticIdOf(backend);
  return appGames.includes('draw_off') && !!id && criticInfo(id).takesKey && !ready;
}
