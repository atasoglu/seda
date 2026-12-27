// Word rules of the desktop demo (canli-demo/sosyal.py and motor.py)
const lower = (s) => s.replaceAll("İ", "i").replaceAll("I", "ı").toLowerCase();
export const wordsOf = (s) => lower(s).match(/[\p{L}\p{N}_]+/gu) ?? [];
const plain = (s) => lower(s).replaceAll("'", "").match(/[a-zçğıöşü]+|\d+/g) ?? [];
const PATTERNS = {
  greeting: "merhaba|merhabalar|selam|selamlar|günaydın|iyi günler|iyi akşamlar|tünaydın|hoş bulduk|hey|alo",
  wellbeing: "ne haber|naber|nasılsın|nasılsınız|nasıl gidiyor|nasıl gidiyor hayat|iyi misin|iyi misiniz|ne var ne yok|ne yapıyorsun|ne yapıyorsunuz|napıyorsun|keyifler nasıl|sen nasılsın|siz nasılsınız|günün nasıl geçiyor",
  fine: "iyiyim|ben de iyiyim|ben iyiyim|çok iyiyim|fena değilim|iyidir|bendeniz iyiyim",
  thanks: "teşekkürler|teşekkür ederim|teşekkür ediyorum|çok teşekkürler|çok teşekkür ederim|sağ ol|sağol|sağ olun|eyvallah|eline sağlık|çok yardımcı oldun|çok yardımcı oldunuz|çok sağ ol",
  goodbye: "görüşürüz|sonra görüşürüz|hoşça kal|hoşçakal|hoşça kalın|kendine iyi bak|kendinize iyi bakın|iyi geceler|bay bay|güle güle",
  approval: "tamam|tamamdır|anladım|peki|olur|güzel|çok güzel|çok iyi|süper|harika|yeterli|bu kadar yeterli|baya iyi|bayağı iyi",
};
const FILLERS = new Set("ya ee e ıı ı eee hmm canım seda seninle gayet valla vallahi çok işte o zaman iyi".split(" "));
const SEQUENCES = Object.entries(PATTERNS).flatMap(([kind, l]) => l.split("|").map((p) => [plain(p), kind])).sort((a, b) => b[0].length - a[0].length);
function near(a, b) {                                      // one letter off, long words only: "nasısın"
  if (a === b) return true;
  if (b.length < 6 || Math.abs(a.length - b.length) > 1 || a.slice(0, 2) !== b.slice(0, 2)) return false;
  if (a.length > b.length) [a, b] = [b, a];
  let i = 0; while (i < a.length && a[i] === b[i]) i++;
  return a.slice(i) === b.slice(i + 1) || (a.length === b.length && a.slice(i + 1) === b.slice(i + 1));
}
// True only if every word belongs to a known courtesy. previous: what the assistant said last.
export function isSmallTalk(text, previous = "") {
  const w = plain(text), kinds = new Set(); if (!w.length || w.length > 14) return false;
  for (let i = 0; i < w.length;) {
    const hit = SEQUENCES.find(([p]) => p.length <= w.length - i && p.every((x, j) => near(w[i + j], x)));
    if (hit) { kinds.add(hit[1]); i += hit[0].length; } else if (FILLERS.has(w[i])) i++; else return false;
  }
  if (!kinds.size) return false;
  return !(kinds.size === 1 && kinds.has("approval") && (text.includes("?") || !previous || previous.trimEnd().endsWith("?")));   // "tamam" may answer a question
}
// "dur", "sus", "tamam yeter" ... only if the whole utterance is that. "dur bir de şunu sorayım" is a new question.
const STOP = new Set("dur durdur durun dursana sus susun sussana yeter kes bekle bekleyin".split(" ")), AROUND = new Set("tamam tamamdır lütfen artık bir dakika saniye hadi ya şimdi seda hop hey ok peki orada burada az biraz".split(" "));
const WAIT = new Set(["bir dakika", "bir saniye", "tamam bir dakika", "hop bir dakika", "bir dakika bir dakika", "bir dakika lütfen", "bir saniye lütfen"]);
export function isStop(text) { const w = plain(text); return w.length > 0 && w.length <= 5 && w.every((x) => STOP.has(x) || AROUND.has(x)) && (w.some((x) => STOP.has(x)) || WAIT.has(w.join(" "))); }
// What is left of a stop word when echo cancellation has eaten its beginning: "artık", "tamam". Only for speech that has already cut the assistant off.
export function isStopRemainder(text) { const w = plain(text); return w.length > 0 && w.length <= 3 && w.every((x) => STOP.has(x) || AROUND.has(x)); }
const SHORT = new Set(("evet hayır yok var dur durun sus bekle yeter tamam tamamdır olur olmaz peki neden niye niçin nasıl anladım başka devam kapat " +
  "merhaba selam teşekkürler sağol lütfen doğru yanlış aynen harika güzel süper günaydın hoşçakal görüşürüz efendim kim ne nerede").split(" "));
// A cough gives no words, or one unexpected word with a low speech score
export const isNotSpeech = (text, score) => { const w = wordsOf(text); return !w.length || (score < 0.8 && w.length < 2 && !SHORT.has(w[0])); };
export const stripListMarks = (s) => s.replace(/^\s*(?:[-*•#]+|\p{Nd}{1,2}[.)])\s+/gmu, "").replaceAll("**", "").trim();
