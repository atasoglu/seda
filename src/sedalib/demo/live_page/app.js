import { SedaLive } from "./remote.js";
import { createOrb } from "./orb.js";

// Browsers may refuse storage, for example in a frame: then the settings last as long as the page
let kept = {}; const memo = (() => { try { localStorage.getItem("seda"); return localStorage; } catch { return { getItem: (k) => kept[k] ?? null, setItem: (k, v) => { kept[k] = v; }, removeItem: (k) => { delete kept[k]; } }; } })();
const $ = (id) => document.getElementById(id), body = document.body, orb = createOrb($("orb"));
const saved = { silence: 500, echo: true, microphone: "", vision: false, ...JSON.parse(memo.getItem("seda") ?? "{}") }, save = () => memo.setItem("seda", JSON.stringify(saved));
const el = (tag, cls = "", text = "") => { const e = document.createElement(tag); e.className = cls; e.textContent = text; return e; }, gb = (n) => (n / 1e9).toFixed(1).replace(".", ","), show = (view) => { body.dataset.view = view; };
export let seda = null;                                       // the running assistant
let progress = null, turns = new Map(), partial = null, picture = null, awake = null;

const STATE = { off: "Mikrofon kapalı", waiting: "Sizi dinliyorum", listening: "Dinliyorum", thinking: "Düşünüyorum", speaking: "Konuşuyorum" }, SOURCE = { talker: "Talker", stall: "Hazır cümle", reasoner: "Reasoner", small_talk: "Chat" };

// --- welcome and loading
const unsupported = (text) => { $("reason").textContent = text; show("unsupported"); }, late = (ms) => new Promise((_, no) => setTimeout(() => no(Error("no answer")), ms));
async function welcome() { try { await firstPage(); } catch (e) { console.error(e); unsupported("Sayfa bu tarayıcıda başlatılamadı. Bilgisayarda, güncel Chrome ya da Edge ile açın."); } }
async function firstPage() {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorklet) return unsupported("Tarayıcı mikrofona erişemiyor. Sayfayı güvenli bir adresten (https) ve güncel bir tarayıcıyla açın.");
  $("start").textContent = seda && turns.size ? "Sohbete dön" : "Başla"; $("size").textContent = ""; show("welcome");
}
async function start() {
  if (seda && (seda.vision || !saved.vision)) { ready(); return listen(); }
  show("loading"); $("pause").hidden = true; $("loading-text").classList.remove("problem"); bar(1, "Bağlanıyor"); $("loading-text").textContent = saved.vision ? "İlk seferde görüntü modeli de yükleniyor." : "";
  try { if (seda) await seda.loadVision(); else seda = await SedaLive.open({ onEvent, vision: saved.vision, timing: { silence: saved.silence } }); }
  catch (e) { console.error(e); $("percent").textContent = ""; progress = null; $("loading-text").classList.add("problem"); $("loading-text").textContent = "Sunucuya bağlanılamadı."; $("pause").hidden = false; $("pause").textContent = "Yeniden dene"; return; }
  progress = null; ready(); await listen();
}
function ready() { $("add-image").hidden = !saved.vision; show("talk"); stayAwake(); }
function bar(p, text) { progress = p; $("percent").textContent = text ?? `%${Math.floor(p * 100)}`; $("percent").setAttribute("aria-valuenow", Math.floor(p * 100)); }

async function home() { seda.pause(); partial?.remove(); partial = null; micButton(); awake?.release().catch(() => {}); awake = null; await welcome(); $("start").focus({ preventScroll: true }); }

const stayAwake = async () => { if (seda && body.dataset.view === "talk" && document.visibilityState === "visible") awake = await navigator.wakeLock?.request("screen").catch(() => null); };   // phones dim while one only talks
document.addEventListener("visibilitychange", stayAwake);

// --- microphone
async function listen() {
  try { await seda.listen({ deviceId: saved.microphone, echo: saved.echo }); if (body.dataset.view !== "talk") return mute(); await microphones(); }
  catch (e) {
    if (saved.microphone && ["OverconstrainedError", "NotFoundError"].includes(e.name)) { saved.microphone = ""; save(); return listen(); }
    problem(e.name === "NotAllowedError" ? "Mikrofon izni verilmedi. Adres çubuğundaki kilit simgesinden izin verip yeniden deneyin." : e.name === "NotFoundError" ? "Mikrofon bulunamadı." : "Mikrofon açılamadı.");
  }
  micButton();
}
function micButton() { const on = !!seda?.microphone; $("mic").title = on ? "Mikrofonu kapat" : "Mikrofonu aç"; $("mic").setAttribute("aria-label", $("mic").title); $("mic").setAttribute("aria-pressed", on); }
function mute() { seda.mute(); partial?.remove(); partial = null; micButton(); }
async function microphones() {
  const list = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput" && d.deviceId && !["default", "communications"].includes(d.deviceId));
  $("microphone").replaceChildren(new Option("Tarayıcının seçtiği", ""), ...list.map((d, i) => new Option(d.label || `Mikrofon ${i + 1}`, d.deviceId))); $("microphone").value = saved.microphone;
}

// --- conversation
const bottom = () => { const t = $("talk"); if (t.scrollHeight - t.scrollTop - t.clientHeight < 160) t.scrollTo({ top: t.scrollHeight }); };
const chatting = (on) => { body.classList.toggle("chatting", on); $("new-chat").disabled = !on; };
const add = (e) => { chatting(true); $("log").append(e); $("talk").scrollTo({ top: $("talk").scrollHeight }); return e; };
function turn(n) { let t = turns.get(n); if (!t) { t = { box: el("div", "turn"), card: el("div", "card"), reply: el("div", "reply"), lines: [] }; t.card.append(t.reply); t.box.append(t.card); turns.set(n, t); add(t.box); } return t; }
const problem = (text) => add(el("p", "problem", text));
// Words appear as they are heard
function flow(line) { const n = Math.ceil(line.progress() * line.words.length); while (line.shown < n) { line.p.append(line.shown ? " " : "", el("span", "", line.words[line.shown++])); bottom(); } }
function onEvent(type, d) {
  if (type === "partial") { partial ??= add(el("p", "user partial")); partial.textContent = d.text; bottom(); return; }
  if (["not-speech", "discarded", "stopped"].includes(type)) { partial?.remove(); partial = null; }
  if (type === "user") {
    const t = turn(d.turn), p = el("p", partial ? "user settled" : "user", d.text); if (d.image && picture) { p.prepend(picture.img); picture.box.remove(); picture = null; } t.box.prepend(p); partial?.remove(); partial = null;
  }
  if (type === "say") {
    const t = turn(d.turn), p = el("p", d.kind); if (t.source !== SOURCE[d.source]) p.append(el("small", "", (t.source = SOURCE[d.source]))); t.reply.append(p);
    const line = { p, words: d.text.split(/\s+/), shown: 0, progress: d.progress }; t.lines.push(line);
  }
  if (type === "say" || type === "done") measured(d.turn, d.times); if (type === "done" && d.times.sound) { results.push(d.times); if ($("stats").open) showNumbers(); }
  if (type === "thought") {
    const t = turn(d.turn); if (!t.thought) { t.thought = el("details"); t.thought.append(el("summary"), el("div")); t.card.insertBefore(t.thought, t.times ?? null); }
    t.thought.classList.toggle("busy", !d.end); t.thought.firstChild.textContent = d.end ? "Düşünme" : "Düşünüyor"; t.thought.lastChild.textContent = d.text.replace(/^thought\n/, "").trim(); bottom();
  }
  if (["interrupted", "stopped"].includes(type)) { const t = turns.get(d.turn), cut = t?.lines.findLast((l) => l.shown); if (cut && cut.shown < cut.words.length) cut.p.append("…"); if (t) { for (const l of t.lines) if (!l.shown) l.p.remove(); t.lines = []; if (t.thought) { t.thought.classList.remove("busy"); t.thought.firstChild.textContent = "Düşünme"; } } }
  if (type === "microphone-lost") { mute(); problem("Mikrofonun bağlantısı kesildi."); }
  if (type === "error") { console.error(d.message); micButton(); problem(d.lost ? "Sunucuyla bağlantı kesildi. Sayfayı yenileyin." : "Bir şeyler ters gitti. Yeniden sorabilirsiniz."); }
}
function newChat() {
  seda.newChat(); turns = new Map(); partial = null; if (picture) URL.revokeObjectURL(picture.img.src); picture = null; const old = [...$("log").children]; for (const e of old) e.classList.add("leave"); chatting(false);
  setTimeout(() => { for (const e of old) e.remove(); }, 350);
}

// --- measurements: from the end of the user's words, the wait that decides they have finished included
const sec = (ms) => `${(ms / 1000).toFixed(2).replace(".", ",")} sn`, median = (a) => { const s = a.filter((x) => x > 0).sort((x, y) => x - y); return s.length ? (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2 : null; }, results = [];
const rows = (list) => list.filter(([, v]) => v).flatMap(([k, v]) => [el("dt", "", k), el("dd", "", v)]);
function measured(n, x) {
  const t = turns.get(n); if (!t || !x.sound) return; if (!t.times) { t.times = el("details", "times"); t.times.append(el("summary"), el("dl")); t.card.append(t.times); }
  t.times.firstChild.textContent = `İlk ses ${sec(x.sound)}`; const [thinking, speed] = [x.thought - x.thinking, x.speed];
  t.times.lastChild.replaceChildren(...rows([["Sözün bittiğini anlama", x.confirmed && sec(x.confirmed)], ["İlk ses", sec(x.sound)], ["Asıl cevabın sesi", x.answerSound && sec(x.answerSound)], ["Düşünme", x.tokens && thinking > 0 && `${sec(thinking)}, ${x.tokens} token`], ["Üretme hızı", speed && `${Math.round(speed)} token/sn`]]));
}
const summary = () => [["İlk ses, ortanca", median(results.map((r) => r.sound)) && `${sec(median(results.map((r) => r.sound)))} (${results.length} cevap)`], ["Asıl cevabın sesi, ortanca", median(results.map((r) => r.answerSound)) && sec(median(results.map((r) => r.answerSound)))], ["Üretme hızı, ortanca", median(results.map((r) => r.speed)) && `${Math.round(median(results.map((r) => r.speed)))} token/sn`],
  ["Sunucuya bağlanma", seda && sec(seda.openMs)]];
const showNumbers = () => $("numbers").replaceChildren(...rows(summary()));
const browser = () => navigator.userAgentData?.brands?.findLast((b) => !/Not.?A.?Brand/i.test(b.brand)), report = () => ["Seda Live ölçümleri (sunucu sürümü)", ...rows([["Tarayıcı", browser() ? `${browser().brand} ${browser().version}, ${navigator.userAgentData.platform}` : navigator.userAgent], ...summary()]).reduce((a, e, i) => (i % 2 ? (a[a.length - 1] += ": " + e.textContent) : a.push(e.textContent), a), []), "", "Cevaplar (ilk ses, asıl cevap, düşünme token'ı, token/sn):", ...results.map((r, i) => `${i + 1}. ${sec(r.sound)}, ${r.answerSound ? sec(r.answerSound) : "-"}, ${r.tokens ?? "-"}, ${r.speed ? Math.round(r.speed) : "-"}`)].join("\n");

// --- images: they go to the server, only the Reasoner sees them
async function addImage(file) {
  if (!seda?.vision || !file || body.dataset.view !== "talk") return; if (!file.type.startsWith("image/")) return problem("Yalnız görüntü eklenebilir.");
  removeImage(false); const box = el("div", "picture reading"), img = el("img"), x = el("button", "round"); img.src = URL.createObjectURL(file); img.alt = "Eklenen görüntü"; x.type = "button"; x.title = "Görüntüyü kaldır"; x.setAttribute("aria-label", x.title); x.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7 7 17"/></svg>'; x.onclick = () => removeImage();
  const mine = (picture = { box, img }); box.append(img, x); add(box);
  try { await seda.attachImage(file); } catch (e) { console.error(e); if (picture === mine) removeImage(); problem("Bu görüntü açılamadı. JPEG ya da PNG deneyin."); } finally { box.classList.remove("reading"); }
}
function removeImage(tell = true) { if (!picture) return; URL.revokeObjectURL(picture.img.src); picture.box.remove(); picture = null; if (tell) seda.removeImage(); if (!$("log").children.length) chatting(false); }

(function frame() {
  requestAnimationFrame(frame); if (!seda || body.dataset.view !== "talk") return orb.set(body.dataset.view === "loading" ? "loading" : "still", 0, progress);
  const s = seda.state; orb.set(s, seda.level); if (body.dataset.state !== s) body.dataset.state = s; if ($("state").textContent !== STATE[s]) { $("state").textContent = STATE[s]; $("state").classList.remove("new"); void $("state").offsetWidth; $("state").classList.add("new"); } $("stop").classList.toggle("on", s === "thinking" || s === "speaking");
  for (const t of turns.values()) for (const l of t.lines) if (l.shown < l.words.length) flow(l);
})();

// --- controls
$("start").onclick = start; $("pause").onclick = start; $("stop").onclick = () => seda.stopAnswer(); $("new-chat").onclick = newChat; $("home").onclick = home;
$("mic").onclick = async () => { $("mic").disabled = true; if (seda.microphone) mute(); else await listen(); $("mic").disabled = false; };
addEventListener("keydown", (e) => { if (e.key === "Escape" && seda && !$("settings").open) seda.stopAnswer(); });
$("vision").checked = saved.vision; $("vision").onchange = (e) => { saved.vision = e.target.checked; save(); };
$("add-image").onclick = () => $("file").click(); $("file").onchange = (e) => { addImage(e.target.files[0]); e.target.value = ""; };
addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/")); if (f) addImage(f); });
for (const type of ["dragover", "dragleave", "drop"]) addEventListener(type, (e) => { e.preventDefault(); body.classList.toggle("dropping", type === "dragover" && !!seda?.vision); if (type === "drop") addImage(e.dataTransfer.files[0]); });
$("stats").ontoggle = () => { if ($("stats").open) showNumbers(); };
$("copy").onclick = async (e) => { const b = e.target, ok = await navigator.clipboard.writeText(report()).then(() => true, () => false); b.textContent = ok ? "Kopyalandı" : "Kopyalanamadı"; setTimeout(() => { b.textContent = "Ölçümleri kopyala"; }, 1800); };
$("open-settings").onclick = () => { showNumbers(); microphones().catch(() => {}); $("settings").showModal(); };
const silence = () => { $("silence-value").textContent = (saved.silence / 1000).toFixed(2).replace(".", ",") + " sn"; }; $("silence").value = saved.silence; silence(); $("silence").oninput = (e) => { saved.silence = +e.target.value; silence(); save(); if (seda) seda.silence = saved.silence; };
$("echo").checked = saved.echo; $("echo").onchange = (e) => { saved.echo = e.target.checked; save(); if (seda?.microphone) listen(); }; $("microphone").onchange = (e) => { saved.microphone = e.target.value; save(); if (seda?.microphone) listen(); };
welcome();
