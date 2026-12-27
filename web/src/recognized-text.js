// Spoken-form Turkish to written form: numbers as digits, punctuation, casing, apostrophes.
// Port of sedalib/itn.py and sedalib/formatter.py; test/text.mjs checks it against them.
const ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"], TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"];
const SCALES = [[1e12, "trilyon"], [1e9, "milyar"], [1e6, "milyon"], [1e3, "bin"]], BIG = new Set(["milyon", "milyar", "trilyon"]);
const ones = new Map(ONES.map((w, i) => [w, i]).slice(1)), tens = new Map(TENS.map((w, i) => [w, i * 10]).slice(1)), scales = new Map(SCALES.map(([n, w]) => [w, n]));
const small = new Map([...ones, ...tens]), WORDS = new Map([...small, ["yüz", 100], ...scales]), byLength = [...WORDS.keys()].sort((a, b) => b.length - a.length);
const SUFFIXES = new Set(`de da te ta den dan ten tan e a ye ya i ı u ü yi yı yu yü in ın un ün nin nın nun nün le la yle yla
ler lar lerde larda lerden lardan lere lara leri ları lerin ların lerle larla si sı su sü sine sına suna süne sini sını sunu sünü sinde sında sunda sünde sinden sından sundan sünden
inde ında unda ünde ine ına una üne ini ını unu ünü inden ından undan ünden deki daki teki taki ndeki ndaki lik lık luk lük li lı lu lü er ar şer şar
inci ıncı uncu üncü nci ncı ncu ncü`.split(/\s+/));

const under1000 = (n) => { const h = Math.floor(n / 100), t = Math.floor((n % 100) / 10), o = n % 10; return [h ? (h === 1 ? "yüz" : `${ONES[h]} yüz`) : "", TENS[t], ONES[o]].filter(Boolean).join(" "); };
export function numberToWords(n) {
  if (n === 0) return "sıfır";
  const words = [];
  for (const [scale, name] of SCALES) { const q = Math.floor(n / scale); n %= scale; if (q) words.push(scale === 1000 && q === 1 ? name : `${under1000(q)} ${name}`); }
  if (n) words.push(under1000(n));
  return words.join(" ");
}
function splitWord(w) {
  if (WORDS.has(w)) return [w, ""];
  for (const base of byLength) {
    const stem = base === "dört" && w.startsWith("dörd") ? "dörd" : base;
    if (!w.startsWith(stem)) continue;
    const suffix = w.slice(stem.length);
    if (SUFFIXES.has(suffix)) return stem === "dört" && "aeıioöuü".includes(suffix[0]) ? null : [base, suffix];
  }
  return null;
}
const looksNumeric = (w) => byLength.some((b) => b.length > 2 && w.startsWith(b)) && !splitWord(w);
function value(words) {
  let total = 0, group = 0;
  for (const w of words) if (scales.has(w)) { total += (group || 1) * scales.get(w); group = 0; } else if (w === "yüz") group = (group || 1) * 100; else group += WORDS.get(w);
  const n = total + group;
  return n && numberToWords(n) === words.join(" ") ? n : null;
}
function numberAt(toks, i, single, vocab = WORDS) {
  let j = i; while (j < toks.length && vocab.has(toks[j])) j++;
  for (let end = Math.min(j + 1, toks.length); end > i; end--) {
    const sp = splitWord(toks[end - 1]);
    if (!sp || !vocab.has(sp[0])) continue;
    const words = [...toks.slice(i, end - 1), sp[0]];
    if (value(words) === null) continue;
    if (end === j && end < toks.length && looksNumeric(toks[end])) return null;
    if (words.length === 1 && !(single || (tens.has(sp[0]) && sp[0] !== "on"))) continue;
    return { end, words, suffix: sp[1] };
  }
  return null;
}
const digits = (n) => (n >= 10000 ? String(n).replace(/\B(?=(\d{3})+$)/g, ".") : String(n));
const render = (words, suffix) => (BIG.has(words.at(-1)) && words.length > 1 ? `${digits(value(words.slice(0, -1)))} ${words.at(-1)}${suffix}` : digits(value(words)) + (suffix && `'${suffix}`));
const split = (s) => s.split(/\s+/).filter(Boolean);
export function itn(text) {
  const toks = split(text), out = [];
  for (let i = 0; i < toks.length;) {
    const percent = toks[i] === "yüzde", start = percent ? i + 1 : i;
    const m = numberAt(toks, start, percent) || (toks[start + 1] === "virgül" ? numberAt(toks, start, true) : null);
    if (!m) { out.push(toks[i++]); continue; }
    let { end } = m, r = render(m.words, m.suffix);
    if (!m.suffix && !BIG.has(m.words.at(-1)) && end + 1 < toks.length && toks[end] === "virgül") {
      const f = numberAt(toks, end + 1, true, small);
      if (f) {
        r += `,${value(f.words)}`; end = f.end;
        if (f.suffix) r += `'${f.suffix}`; else if (end < toks.length && BIG.has(splitWord(toks[end])?.[0])) r += ` ${toks[end++]}`;
      }
    }
    out.push((percent ? "%" : "") + r); i = end;
  }
  return out.join(" ");
}

// BERT WordPiece for words that are already split: [CLS] pieces [SEP], at most 128 tokens
export class Tokenizer {
  constructor(json) { this.vocab = new Map(Object.entries(json.model.vocab)); this.unk = this.vocab.get("[UNK]"); this.cls = this.vocab.get("[CLS]"); this.sep = this.vocab.get("[SEP]"); }
  encode(words, max = 128) {
    const ids = [], owner = [];
    words.forEach((w, k) => {
      const clean = w.replace(/[\u0000\ufffd]|(?![\t\n\r])\p{C}/gu, "").replace(/[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u{20000}-\u{2ceaf}\u{2f800}-\u{2fa1f}]/gu, " $& ");
      for (const part of clean.match(/[\p{P}$+<=>^`|~]|[^\s\p{P}$+<=>^`|~]+/gu) || []) for (const id of this.piece(part)) { ids.push(id); owner.push(k); }
    });
    return { ids: Int32Array.from([this.cls, ...ids.slice(0, max - 2), this.sep]), owner: [null, ...owner.slice(0, max - 2), null] };
  }
  piece(word) {
    const c = [...word], out = []; if (c.length > 100) return [this.unk];
    for (let a = 0; a < c.length;) { let b = c.length, id; for (; b > a; b--) if ((id = this.vocab.get((a ? "##" : "") + c.slice(a, b).join(""))) !== undefined) break; if (b === a) return [this.unk]; out.push(id); a = b; }
    return out;
  }
}

const PUNCT = ["", ",", ".", "?", "!", ":", ";"], WINDOW = 48, upper = (s) => s.replaceAll("i", "İ").replaceAll("ı", "I").toUpperCase();
const argmax = (l, a, b) => { let k = a; for (let i = a + 1; i < b; i++) if (l[i] > l[k]) k = i; return k - a; };
export class Formatter {
  constructor(model, tokenizerJson) { this.model = model; this.tokenizer = new Tokenizer(tokenizerJson); }
  labels(words) {
    const out = [];
    for (let s = 0; s < words.length; s += WINDOW) {
      const part = words.slice(s, s + WINDOW), { ids, owner } = this.tokenizer.encode(part), l = this.model.run(ids);
      part.forEach((_, i) => { const j = owner.indexOf(i) * 18; out.push(j < 0 ? [0, 0, 0] : [argmax(l, j, j + 7), argmax(l, j + 7, j + 10), argmax(l, j + 10, j + 18)]); });
    }
    return out;
  }
  format(text) {
    const words = split(itn(text)), labels = this.labels(words); let start = true;
    return words.map((w, i) => {
      let [p, c, a] = labels[i]; if (start && c === 0) c = 1;                        // the word after . ? ! starts a sentence
      start = ".?!".includes(PUNCT[p]) && p > 0;
      if (!/\p{Nd}/u.test(w)) {
        const ch = [...w]; if (a > 0 && a < ch.length) w = ch.slice(0, -a).join("") + "'" + ch.slice(-a).join("");
        if (c === 1) { const f = [...w][0]; w = upper(f) + w.slice(f.length); } else if (c === 2) { const k = w.indexOf("'"); w = k < 0 ? upper(w) : upper(w.slice(0, k)) + (k + 1 < w.length ? w.slice(k) : ""); }
      }
      return w + PUNCT[p];
    }).join(" ");
  }
}
