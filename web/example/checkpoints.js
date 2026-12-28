// One conversation of 18 turns with the language model alone, the way the assistant asks it: read ahead, route, Talker, Reasoner.
// Some questions come in two pieces (the user had only paused) and some answers are cut off. From turn 13 on, the oldest turn leaves the history.
import { LanguageModel } from "../seda-live/src/language-model.js";

const TURNS = [
  ["Merhaba, bana Konya'yı anlatır mısın?", "Konya, İç Anadolu'da yer alan ve yüzölçümü bakımından Türkiye'nin en büyük ili olan şehirdir. Selçuklu Devleti'ne başkentlik yapmıştır. Mevlana Müzesi, Alaaddin Tepesi ve İnce Minareli Medrese en çok gezilen yerleridir. Yakınındaki Çatalhöyük ise 9000 yıllık bir yerleşimdir."],
  ["Nüfusu ne kadar?", "Konya'nın nüfusu yaklaşık 2 milyon 300 bindir."],
  ["Peki ne yenir orada?", "En bilinen yemeği etli ekmektir. Fırın kebabı, bamya çorbası ve tirit de çok sevilir. Tatlı olarak höşmerim ve sac arası deneyebilirsiniz."],
  ["Ankara'dan nasıl giderim?", "Yüksek hızlı trenle yaklaşık 1 saat 45 dakikada gidebilirsiniz. Otobüs 3 saat 30 dakika kadar sürer. Arabayla yol yaklaşık 260 kilometredir."],
  ["Tren saat kaçta kalkıyor?", "Güncel saatleri göremiyorum. TCDD'nin uygulamasından o günün seferlerine bakabilirsiniz."],
  ["Bir günde nereleri gezebilirim?", "Sabah Mevlana Müzesi'yle başlayın. Ardından Alaaddin Tepesi'ne yürüyün ve Karatay Medresesi'nde çinileri görün. Öğle yemeğinde etli ekmek yiyin. Öğleden sonra Sille köyüne geçin. Akşamı Meram bağlarında bir çay bahçesinde bitirebilirsiniz."],
  ["Sille nerede?", "Sille, Konya'nın Selçuklu ilçesinde, şehir merkezine yaklaşık 8 kilometre uzaklıkta eski bir köydür."],
  ["Orada ne var?", "Aya Elenia Kilisesi, taş evler, kayaya oyulmuş mağaralar ve küçük çömlek atölyeleri var."],
  ["Çocukla gitmek uygun mu?", "Evet, uygundur. Tropikal Kelebek Bahçesi ve Bilim Merkezi çocukların ilgisini çeker. Yaz aylarında öğle sıcağından kaçınmanızı öneririm."],
  ["Hava nasıl olur nisanda?", "Nisanda gündüzleri 17 derece civarında, geceleri 5 derece civarında olur. Yağmur ihtimaline karşı yanınıza ince bir mont alın."],
  ["Kaç gün kalmalıyım?", "Şehir merkezi için 2 gün yeterlidir. Çatalhöyük ve Beyşehir Gölü'nü de görmek isterseniz 3 gün ayırın."],
  ["Beyşehir ne kadar uzak?", "Beyşehir, Konya merkezine yaklaşık 90 kilometre uzaklıktadır. Arabayla 1 saat 15 dakika sürer."],
  ["Bana bütçe çıkarır mısın, iki kişi için?", "İki kişi için kabaca şöyle düşünebilirsiniz. Önce ulaşımı, sonra 2 gecelik konaklamayı, ardından günde 3 öğün yemeği ve müze biletlerini toplayın. Fiyatlar sık değiştiği için rakamı güncel sitelerden almak en doğrusudur."],
  ["Bu fotoğraftaki yer neresi?", "Fotoğrafta turkuaz kubbesiyle Mevlana Türbesi görünüyor."],
  ["Kubbesi neden bu renk?", "Kubbe, firuze renkli çinilerle kaplıdır. Bu yüzden Yeşil Kubbe diye anılır."],
  ["Teşekkür ederim, bir de müze ücretli mi?", "Mevlana Müzesi'ne giriş uzun süredir ücretsizdir. Yine de gitmeden önce müzenin sitesine bakmanızı öneririm."],
  ["Pazartesi açık mı?", "Mevlana Müzesi genellikle haftanın her günü açıktır, ama bayramlarda saatler değişebilir."],
  ["Özetler misin planı?", "Trenle gidin, 2 gece kalın, ilk gün merkezi, ikinci gün Sille ve Beyşehir'i gezin."]
];
const PAUSED = new Set([4, 9, 15]), CUT = new Set([5, 10, 16]);

// Counts the prompt tokens that each request reads. Greedy, so that two runs can be compared word by word.
class Measured extends LanguageModel {
  constructor(wllama, config, router) {
    super(wllama, { ...config, reasoner: { ...config.reasoner, sampling: { ...config.reasoner.sampling, temperature: 0 } } }, router);
    this.read = 0;
  }
  complete(prompt, options) {
    let counted = false; const { onData } = options;
    return super.complete(prompt, { ...options, timings_per_token: true, onData: (c) => { if (c.timings && !counted) { counted = true; this.read += c.timings.prompt_n; } onData(c); } });
  }
}

const aborted = (e) => { if (e.name !== "AbortError") throw e; };

// onTurn gets one row per turn: milliseconds and prompt tokens read before and after the user's last word
export async function conversation({ wllama, config, router, image, turns = TURNS.length, cutAfter = 1000, onTurn = () => {} }) {
  const m = new Measured(wllama, config, router), history = [], rows = []; await m.warm();
  for (let n = 1; n <= turns; n++) {
    const [text, answer] = TURNS[n - 1], shown = n === 14 ? image : undefined;
    m.read = 0; let t = performance.now(); await m.prime(history, shown);
    const row = { turn: n, ahead: performance.now() - t, readAhead: m.read };
    if (PAUSED.has(n)) {
      const stop = new AbortController(), half = text.slice(0, text.length / 2), work = Promise.all([m.route(history, half, stop.signal), m.talk(history, half, stop.signal, () => false)]).catch(aborted);
      setTimeout(() => stop.abort(new DOMException("resumed", "AbortError")), 300); await work;
    }
    m.read = 0; t = performance.now(); const since = () => performance.now() - t; let said = "", reply = ""; const stop = new AbortController();
    if (!shown && !history.some((h) => h[2])) { await m.route(history, text, stop.signal); row.route = since(); }
    await m.talk(history, text, stop.signal, (x) => { said += x; return /[.!?…]/.test(x); }); row.talker = since();
    const cut = CUT.has(n) && setTimeout(() => stop.abort(new DOMException("interrupted", "AbortError")), cutAfter);
    await m.reason(history, text, stop.signal, { thought: () => { row.thinking ??= since(); }, answer: (x) => { reply += x; if (x.trim()) row.answer ??= since(); } }, { image: shown }).catch(aborted); clearTimeout(cut);
    Object.assign(row, { read: m.read, said, reply: cut ? "" : reply }); rows.push(row); onTurn(row);
    history.push([text, cut ? answer.slice(0, answer.length / 3) + "…" : answer, shown]);
  }
  return rows;
}
