// Text to EMA Lightning speech: spelling fixes, alphabet, pieces, timing plan, streaming windows.
// Port of canli-demo/sayi_yazim.py, canli-demo/ema_metin.py and ema_lightning's frontend.py and chunker.py; test/text.mjs checks it against them.
export const VOCAB = [..."\u0000\u0001 !\"%&'(),-./:;?abcdefghijklmnopqrstuvwxyzçöüğış"], NO = new Map(VOCAB.map((c, i) => [c, i]).slice(2)), HOP = 1920, RATE = 48000;

// \b and \w only know ASCII in JavaScript, so word edges are written out
const W = "[\\p{L}\\p{N}_]", B = `(?:(?<=${W})(?!${W})|(?<!${W})(?=${W}))`, re = (s) => new RegExp(s.replaceAll("\\b", B), "gu");
const HOUR = "([01]?\\d|2[0-4])", LI = { 2: "ikili", 3: "üçlü", 4: "dörtlü", 5: "beşli", 6: "altılı", 8: "sekizli", 10: "onlu" };
const FIXES = [
  [re("(\\d+)\\s?(?:[ıiuü]?nc[ıiuü])\\b"), "$1."],                                      // 29ıncı -> 29.
  [re(`(?<![\\d.,])${HOUR}\\.([0-5]\\d)(?=['’][dt])`), "$1:$2"],                          // 11.30'dur -> 11:30'dur
  [re(`(\\b[Ss]aat(?:ler)?(?:i)?\\s)${HOUR}\\.([0-5]\\d)(?![\\d.,]\\d)`), "$1$2:$3"],     // saat 10.30 -> saat 10:30
  [re(`(\\b[Ss]aat\\s\\d{1,2}:\\d\\d\\s(?:ile|ve|-)\\s)${HOUR}\\.([0-5]\\d)`), "$1$2:$3"],
  [re("\\b(\\d+)['’]l[iıuü]\\b"), (m, n) => LI[n] ?? m],                                  // 3'lü -> üçlü
  [re("(\\d:\\d\\d)['’][dt][ıiuü]r\\b"), "$1"],
  [re("(?<![\\d.,:])(\\d+)\\.(\\d{1,2})(?![\\d.,]*\\d)"), "$1,$2"],                       // 7.5 -> 7,5 but 1.054 stays
];
export const fixNumbers = (text) => FIXES.reduce((t, [r, to]) => t.replace(r, to), text);

const TYPE = { "’": "'", "‘": "'", "ʼ": "'", "´": "'", "`": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "–": "-", "—": "-", "−": "-", "…": "...", İ: "i", I: "ı" };
export function alphabet(text) {
  let out = "";
  for (let ch of text.replace(/[’‘ʼ´`“”„«»–—−…İI]/g, (c) => TYPE[c]).toLowerCase()) { if (!"çğıöşü".includes(ch)) ch = ch.normalize("NFKD").replace(/\p{M}/gu, ""); out += ch && [...ch].every((c) => NO.has(c)) ? ch : " "; }
  return out.replace(/\s+/g, " ").trim();
}
const UNSAFE = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;
export const cleanInput = (text) => text.replace(/\p{Cs}/gu, "").replace(UNSAFE, " ");

// Numbers, dates, units and symbols as words, with normalizer-tr. Text it refuses is halved, and kept as written if that does not help.
export function reader(normalizer) {
  const halve = (w) => { const mid = w.length >> 1, reach = Math.max(1, w.length >> 2); for (let o = 0; o <= reach; o++) for (const i of [mid - o, mid + o]) if (i > 0 && i < w.length && /[.!?;]$/.test(w[i - 1])) return i; return mid; };
  const spoken = (text) => {
    const o = normalizer.normalize(text, { policy: "Fallback" }); if (o.status === "ok") return o.result.normalized_text;
    const w = text.split(/\s+/).filter(Boolean); if (o.code !== "LimitExceeded" || w.length < 2) return text;
    const h = halve(w); return `${spoken(w.slice(0, h).join(" "))} ${spoken(w.slice(h).join(" "))}`;
  };
  return (text) => {
    const out = [], bytes = new TextEncoder(); let block = [], size = 0;
    for (const w of text.split(/\s+/).filter(Boolean)) { const n = bytes.encode(w).length + 1; if (block.length && size + n > 8192) { out.push(spoken(block.join(" "))); block = []; size = 0; } block.push(w); size += n; }
    if (block.length) out.push(spoken(block.join(" ")));
    return out.join(" ");
  };
}

const CUTS = [[/[.!?]+["')]*(?= )/g, 0.25], [/[,;:](?= )/g, 0.12], [/\S(?= )/g, 0.12]], LIMIT = 180;   // ten seconds of speech
const finish = (p) => (".!?".includes(p.replace(/["')]+$/, "").at(-1) ?? " ") ? p : p.replace(/[,;:\- ]+$/, "") + ".");
export function chunk(text) {
  const out = []; let rest = text.trim();
  while (rest) {
    let cut = rest.length, pause = 0;
    if (cut > LIMIT) { cut = LIMIT; const head = rest.slice(0, LIMIT + 1); for (const [r, gap] of CUTS) { const m = [...head.matchAll(r)].at(-1); if (m) { cut = m.index + m[0].length; pause = gap; break; } } }
    const p = rest.slice(0, cut).trim(); rest = rest.slice(cut).trim(); if (/\p{L}/u.test(p)) out.push([finish(p), pause]);
  }
  if (out.length) out.at(-1)[1] = 0;
  return out;
}

const f = Math.fround, even = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; };
export function words(t) {                                                                // word number of each letter, and where that word starts
  const starts = []; for (let i = 0; i < t.length; i++) if (t[i] !== " " && (i === 0 || t[i - 1] === " ")) starts.push(i);
  const cw = new Int32Array(t.length), ws = new Int32Array(t.length); let w = 0, s = 0;
  for (let i = 0; i < t.length; i++) { if (w + 1 < starts.length && i === starts[w + 1]) { w++; s = i; } cw[i] = w; ws[i] = s; }
  return { cw, ws };
}
export function plan(cw, ws, dur) {                                                       // 32-bit steps where NumPy uses 32 bits
  const L = cw.length, n = cw[L - 1] + 1, len = new Float64Array(n), c = new Float32Array(L), end = new Float32Array(L), top = new Float32Array(n), wl = new Float32Array(n), wo = new Float32Array(n);
  for (let i = 0; i < L; i++) { len[cw[i]] += dur[i]; c[i] = Math.max(dur[i], f(1e-4)); end[i] = (i ? end[i - 1] : 0) + c[i]; top[cw[i]] += c[i]; wl[cw[i]]++; }
  let T = 0, cum = 0; for (let w = 0; w < n; w++) { len[w] = Math.min(250, Math.max(1, even(len[w]))); T += len[w]; wl[w] = Math.max(wl[w], 1); cum = f(cum + wl[w]); wo[w] = cum - wl[w]; } T = Math.min(T, 3000);
  const fw = new Int32Array(T), fg = new Float32Array(T), cg = new Float32Array(L);
  for (let w = 0, t = 0; w < n; w++) for (let k = 0; k < len[w] && t < T; k++, t++) { fw[t] = w; fg[t] = wo[w] + f(f(k / len[w]) * wl[w]); }
  for (let i = 0; i < L; i++) { const w = cw[i], before = f(end[ws[i]] - c[ws[i]]), p = Math.min(1, Math.max(0, f(f(f(end[i] - before) - f(0.5 * c[i])) / Math.max(top[w], f(1e-8))))); cg[i] = wo[w] + f(p * wl[w]); }
  return { fw, cg, fg };
}
export function gaussian(n, seed) {                                                       // seeded normal noise; not NumPy's sequence, so the same seed sounds different on desktop
  let a = (seed * 0x9e3779b9 + 1) >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const x = new Float32Array(n); for (let i = 0; i < n; i += 2) { const r = Math.sqrt(-2 * Math.log(1 - u())), q = 2 * Math.PI * u(); x[i] = r * Math.cos(q); if (i + 1 < n) x[i + 1] = r * Math.sin(q); }
  return x;
}

export class Voice {
  // normalize(text): see reader()
  constructor(model, normalize, { first = 12, window = 100, context = 8 } = {}) { Object.assign(this, { model, normalize, first, window, context }); }
  pieces(text) { const t = cleanInput(fixNumbers(text)); return t.trim() ? chunk(alphabet(this.normalize(t))) : []; }
  latents(piece, seed, noise) {
    const { cw, ws } = words(piece), { h, dur } = this.model.text(Int32Array.from(piece, (c) => NO.get(c) ?? 1)), { fw, cg, fg } = plan(cw, ws, dur);
    return this.model.latents(h, cg, fg, cw, fw, noise ?? gaussian(4 * fw.length * 64, seed));
  }
  *stream(text, seed = 0) {                                                               // 48 kHz mono blocks; stop iterating to cancel
    for (const [k, [piece, pause]] of this.pieces(text).entries()) {
      const lat = this.latents(piece, seed + k), T = lat.length / 64;
      for (let s = 0; s < T;) { const e = Math.min(T, s + (s || k ? this.window : this.first)), a = Math.max(0, s - this.context), b = Math.min(T, e + this.context); yield this.model.decode(lat.slice(a * 64, b * 64)).subarray((s - a) * HOP, (e - a) * HOP); s = e; }
      if (pause) yield new Float32Array(Math.trunc(pause * RATE));
    }
  }
}

// Port of canli-demo/cumle.py: whole sentences out of streamed text; "3. bitiren" is not a sentence end
export function splitSentences(text) {
  const out = []; let at = 0;
  for (const m of text.matchAll(/[.!?…]+["'”’)\]]*\s+(?=\S)/g)) { const end = m.index + m[0].length, next = [...text.slice(end, end + 2)][0]; if (m[0][0] === "." && m[0][1] !== "." && /\p{Nd}$/u.test(text.slice(at, m.index)) && /\p{Ll}/u.test(next)) continue; out.push(text.slice(at, end).trim()); at = end; }
  return [out.filter(Boolean), text.slice(at)];
}
export class Sentences {
  rest = "";
  feed(t) { const [s, r] = splitSentences(this.rest + t); this.rest = r; return s; }
  flush() { const s = this.rest.trim(); this.rest = ""; return s ? [s] : []; }
}
export const tidy = (s) => s.replace(/^\s*(?:[-*•]|\p{Nd}+[.)](?=\s+[A-ZÇĞİÖŞÜ]))\s+/u, "").replace(/[*_#`]+/g, "").replace(/\s+/g, " ").trim();
