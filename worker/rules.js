// Pure rules for the live demo, kept apart so they are easy to test.

// Words that must never reach the projector.
// INSIDE: blocked anywhere inside a name (no real names contain them).
// WHOLE: blocked only as the whole name, so Luna, Dickson or Sexton still show.
const INSIDE = [
  "fuck", "shit", "bitch", "cunt", "asshole", "whore", "slut", "nigger", "nigga", "porn",
  "chutiya", "chootiya", "bhenchod", "behenchod", "benchod", "madarchod", "maderchod", "gandu", "gaandu", "harami", "phuddi", "randi", "bhosd", "gashti",
];
const WHOLE = ["dick", "pussy", "bastard", "fag", "rape", "sex", "nazi", "hitler", "kutta", "kutti", "kamina", "kameena", "lun", "lund", "penis", "boobs"];

export const GUEST = "Guest";

// Turns whatever someone typed into a safe first name for the wall.
export function cleanName(raw) {
  if (typeof raw !== "string") return GUEST;
  const s = raw.normalize("NFKC").trim();
  if (!s || s.length > 40) return GUEST;
  if (/(https?:|www\.|\.[a-z]{2,}\b|@|\/|\\|<|>|\d)/i.test(s)) return GUEST;
  const first = s.split(/\s+/)[0];
  if (!/^[\p{L}][\p{L}\p{M}'’-]*$/u.test(first)) return GUEST;
  if (first.length > 20) return GUEST;
  const low = first.toLowerCase().replace(/[^\p{L}]/gu, "");
  const squashed = low.replace(/(.)\1+/g, "$1");
  const sq = (w) => w.replace(/(.)\1+/g, "$1");
  if (INSIDE.some((w) => low.includes(w) || squashed.includes(sq(w)))) return GUEST;
  if (WHOLE.some((w) => low === w || squashed === sq(w))) return GUEST;
  return first.charAt(0).toUpperCase() + first.slice(1);
}

export function isOpen(nowMs, fromIso, untilIso) {
  const from = Date.parse(fromIso);
  const until = Date.parse(untilIso);
  if (Number.isNaN(from) || Number.isNaN(until)) return false;
  return nowMs >= from && nowMs <= until;
}

// Constant-time compare so the preview key cannot be guessed byte by byte.
export function sameSecret(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || !a || !b) return false;
  const len = Math.max(a.length, b.length);
  let diff = a.length ^ b.length;
  for (let i = 0; i < len; i++) diff |= (a.charCodeAt(i) || 0) ^ (b.charCodeAt(i) || 0);
  return diff === 0;
}

export function isDeviceId(v) {
  return typeof v === "string" && /^[0-9a-f]{32}$/.test(v);
}

export function readCookie(header, name) {
  if (!header) return null;
  for (const part of header.split(";")) {
    const [k, ...rest] = part.trim().split("=");
    if (k === name) return rest.join("=");
  }
  return null;
}

export const LIMITS = { perDevice: 3, defaultCap: 600, previewCap: 100, keepHours: 48 };
