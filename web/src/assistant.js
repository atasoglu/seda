// Conversation and turns: what the desktop demo's server does (canli-demo/motor.py, Oturum and Tur).
// Listening starts work early (prepare); nothing is heard and history does not change until the turn is confirmed.
import { TurnDetector, join } from "./listening.js";
import { Playback } from "./player.js";
import { Sentences, tidy } from "./speech.js";
import { isSmallTalk, isNotSpeech, isStop, isStopRemainder, stripListMarks, wordsOf } from "./rules.js";
const CONTINUE_MS = 2000, STALL_MS = 2000;
const STALLS = ["Biraz daha düşünüyorum.", "Bir saniye daha lütfen.", "Neredeyse hazır.", "Üzerinde çalışıyorum.", "Hemen toparlıyorum.", "Az kaldı.", "Kontrol etmeye devam ediyorum.", "Son bir kez bakıyorum.", "Hemen dönüyorum size.", "Birazdan söylüyorum.", "Biraz daha zaman istiyorum.", "Tamamlamak üzereyim."];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const signal = () => { let set; const p = new Promise((r) => (set = r)); p.set = (v) => { p.value = v; p.ready = true; set(v); }; return p; };
class Queue {
  items = []; waiting = null;
  put(x) { this.items.push(x); this.waiting?.(); }
  async get(ms = Infinity) { if (!this.items.length) await new Promise((r) => { this.waiting = r; if (ms < Infinity) setTimeout(r, ms); }); this.waiting = null; return this.items.length ? this.items.shift() : undefined; }
}

// ears, voice: AudioWorker  model: LanguageModel  output: an audio node at 48 kHz  emit(type, detail): what a page shows
export class Assistant {
  constructor({ ears, voice, model, output, emit = () => {}, timing = {}, headStart = 400 }) {
    Object.assign(this, { ears, voice, model, output, context: output.context, emit, history: [], pending: "", turn: null, candidate: null, count: 0, stalls: 0, peeking: false, utterance: 0, image: null, headStart });
    this.detector = new TurnDetector({
      duck: (on) => this.turn?.playback.duck(on),
      brief: (frames) => this.brief(frames),
      start: ({ interrupting, first }) => { this.utterance++; this.interrupting = interrupting; this.ears.call("reset"); if (interrupting) { this.turn.cancel(); emit("interrupted", { turn: this.turn.no, ms: performance.now() - first }); } emit("listening"); this.nextContext().then((c) => this.model.prime(c.history, this.image ?? c.image)).catch((e) => this.fail(e)); },
      speech: (frames, voiced) => { this.ears.call("feed", { pcm: join(frames) }).catch((e) => this.fail(e)); if (voiced) this.peek(); },
      prepare: (info) => this.prepare(info), resume: () => this.drop(), discard: (reason) => { this.drop(); emit("discarded", { reason }); },
      end: (info) => { if (!info.prepared) this.prepare(info); this.confirm(info); },
    }, timing);
  }
  get busy() { const t = this.turn; return !!t && !t.cancelled && (!t.finished || t.playback.playing); }
  push(frame, at, probability) { this.detector.push(frame, at, probability, this.busy); }
  fail(e) { if (e?.name !== "AbortError") this.emit("error", { message: String(e?.stack ?? e) }); }
  async peek() {                                              // text so far, for the screen; skipped while the last one is running
    if (this.peeking) return; this.peeking = true; const u = this.utterance;
    try { const { text } = await this.ears.call("peek"); if (text && u === this.utterance && this.detector.speaking) this.emit("partial", { text }); } catch (e) { this.fail(e); } finally { this.peeking = false; }
  }
  // image: JPEG bytes for the next question. It is read at once, so that the question does not wait for it; null takes it back
  async attach(image) { this.image = image; if (image) { const { history } = await this.nextContext(); await this.model.prime(history, image).catch((e) => this.fail(e)); } }
  // "dur" is often shorter than what it takes to interrupt
  async brief(frames) { const t = this.turn, { text } = await this.ears.call("brief", { pcm: join(frames) }).catch(() => ({ text: "" })); if (t === this.turn && !t.cancelled && isStop(text)) this.quiet(text); }
  quiet(text) { this.drop(); const t = this.turn; t.stopped = true; t.cancel(); if (!this.detector.speaking) this.detector.forgetBrief(); this.emit("stopped", { turn: t.no, text }); }
  prepare({ rest, score }) { this.drop(); this.turn?.cancel(); this.candidate = new Turn(this, this.count + 1, rest, score); this.candidate.run(); }
  drop() { this.candidate?.cancel(); this.candidate = null; }
  async confirm({ lastVoiced }) {
    const t = (this.confirming = this.candidate); this.candidate = null; t.confirmedAt = performance.now(); t.lastVoiced = lastVoiced;
    await Promise.race([t.heard, sleep(2000)]); if (t.cancelled) return;
    if (isNotSpeech(t.raw, t.score)) { t.cancel(); return this.emit("not-speech", { text: t.raw }); }
    // Said over the answer, after another "dur", or just as the answer ended: be quiet and wait for the next words
    const old = this.turn; if (old && (this.interrupting || old.stopped || this.context.currentTime - old.playback.end < 2) && (isStop(t.raw) || (this.interrupting && isStopRemainder(t.raw)))) { t.cancel(); return this.quiet(t.raw); }
    await t.context; if (t.cancelled) return; this.history = t.history; this.pending = t.pending; this.count = t.no; this.turn = t; const image = t.image && t.image === this.image; if (image) this.image = null;
    this.emit("user", { turn: t.no, text: t.own, image }); t.release(); if (t.cancelled) return;
  }
  // History and unfinished question that the next turn sees
  async nextContext() {
    const t = this.turn; if (!t) return { history: this.history, pending: this.pending };
    await Promise.race([t.heard, sleep(2000)]); const said = t.heardAnswer(), question = [this.pending, t.raw].filter(Boolean).join(" ");
    if (!said && !t.stopped && t.cutAfter !== null && t.cutAfter < CONTINUE_MS) return { history: this.history, pending: question, image: t.image };   // they had only paused: the next words continue the sentence
    return { history: [...this.history, [t.text || question || "(anlaşılamadı)", said || "…", t.image]], pending: "" };
  }
  // The user wants quiet: no answer, and the question is not joined to the next words
  stop() { this.drop(); const t = this.turn; if (!t || !this.busy) return; this.quiet(); }
  // Also takes back a question that was just asked and is not answered yet
  leave() { if (this.confirming !== this.turn) this.confirming?.cancel(); this.stop(); }
  clear() { this.drop(); this.turn?.cancel(); Object.assign(this, { history: [], pending: "", turn: null, image: null }); this.detector.reset(); }
}

class Turn {
  constructor(assistant, no, rest, score) {
    Object.assign(this, { a: assistant, no, rest, score, raw: "", own: "", text: "", history: [], pending: "", parts: [], answers: new Queue(), lines: new Queue(), waitingLines: 0, held: [], released: false, finished: false, cutAfter: null, started: performance.now(), marks: {} });
    this.all = new AbortController(); this.heard = signal(); this.confirmed = signal(); this.playback = new Playback(assistant.context, assistant.output);
  }
  get cancelled() { return this.all.signal.aborted; }
  mark(k) { this.marks[k] ??= performance.now(); }
  cancel() {
    this.playback.stop(); if (this.cancelled) return;
    this.cutAfter = this.finished && !this.playback.sources.length ? null : performance.now() - this.started;
    this.all.abort(); this.confirmed.set(false); this.answers.put(null); this.lines.put(null); this.a.voice.call("stop");
  }
  run() {
    this.context = this.a.nextContext().then((c) => Object.assign(this, c, { image: this.a.image ?? c.image ?? null }));
    Promise.all([this.listen().then(() => this.manage()), this.speak()]).then(() => { if (this.cancelled) return; this.finished = true; this.a.emit("done", { turn: this.no, times: this.times() }); }, (e) => { if (!this.cancelled) { this.a.fail(e); this.cancel(); } });
  }
  async listen() {
    try {
      const r = await this.a.ears.call("finish", { pcm: join(this.rest) }); this.raw = r.text; this.own = r.written; await this.context;
      this.text = this.pending && this.raw ? (await this.a.ears.call("format", { text: `${this.pending} ${this.raw}` })).written : this.own; this.mark("text");
    } finally { this.heard.set(true); }
  }

  // --- what to say
  async manage() {
    if (!this.text || this.cancelled) return this.lines.put(null);
    // One after the other, not side by side: steps with two requests take longer, and the first sound waits for the first sentence.
    const small = !this.pending && isSmallTalk(this.raw, this.history.at(-1)?.[1]);
    const seen = this.image || this.history.some((h) => h[2]);                                  // the router was trained without images
    const route = small ? { label: "chat", by: "rule" } : seen ? { label: "think", by: "image" } : { by: "router", ...((await this.a.model.route(this.history, this.text, this.all.signal)) ?? { label: "think", by: "none" }) }; this.route = route; this.mark("route");
    if (route.label === "chat") {
      const cut = new Sentences(), say = (s) => this.say(tidy(s), "answer", "small_talk");
      await this.a.model.smallTalk(this.history, this.own || this.raw, this.all.signal, (t) => { cut.feed(t).forEach(say); }); cut.flush().forEach(say); return this.lines.put(null);
    }
    const filler = this.firstTalkerSentence(), thinking = Promise.race([filler, sleep(this.a.headStart)]).then(() => this.reason()); filler.catch(() => {}); thinking.catch(() => {});
    const first = await filler, said = []; if (first && !this.answers.items.length) { this.say(first, "filler", "talker"); said.push(wordsOf(first)); }
    for (let stalled = false; !this.cancelled;) {
      const s = await this.answers.get(20);
      if (s === undefined) { if (said.length && !stalled && this.released && !this.waitingLines && !this.playback.playing && (this.a.context.currentTime - this.playback.end) * 1000 >= STALL_MS) { this.say(STALLS[this.a.stalls++ % STALLS.length], "filler", "stall"); stalled = true; } continue; }
      if (s === null) break; const w = wordsOf(s); if (said.some((f) => w.every((x, i) => f[i] === x))) continue;                  // the filler already said it
      this.say(tidy(s), "answer", "reasoner");
    }
    await thinking; this.lines.put(null);
  }
  async firstTalkerSentence() {
    const cut = new Sentences(); let first = null;
    await this.a.model.talk(this.history, this.text, this.all.signal, (t) => { [first] = cut.feed(t); return !!first; }); this.mark("talker"); return first ?? cut.flush()[0] ?? null;
  }
  async reason() {
    const cut = new Sentences(); let listNo = 0, n = 0, shown = 0;
    const put = (s) => { if (n && s.trim() === `${listNo + 1}.`) { listNo++; return; } n++; s = stripListMarks(s); if (!wordsOf(s).length) return; this.mark("answer"); this.answers.put(s); };
    try {
      const r = await this.a.model.reason(this.history, this.text, this.all.signal, { answer: (t) => cut.feed(t).forEach(put),
        thought: (text, tokens, end) => { this.mark("thinking"); if (end) this.mark("thought"); if (this.released && (end || tokens - shown >= 16)) { shown = tokens; this.a.emit("thought", { turn: this.no, text, tokens, end }); } } }, { seed: this.no, image: this.image });
      cut.flush().forEach(put); this.tokens = r.thinkingTokens; this.speed = r.speed;
    } finally { this.answers.put(null); }
  }

  // --- saying it
  say(text, kind, source) { this.waitingLines++; this.lines.put({ text, kind, source }); }
  async speak() {
    for (let line; (line = await this.lines.get()) && !this.cancelled;) {
      const part = { ...line, no: this.parts.length, samples: 0 }; this.parts.push(part);
      await this.a.voice.call("say", { text: line.text, seed: 0 }, (x) => { if (this.cancelled) return; this.mark("audio"); part.samples += x.length; if (this.released) this.play(part, x); else this.held.push([part, x]); });
      part.whole = true; await this.confirmed; this.waitingLines--;
    }
  }
  play(part, x) { const at = this.playback.push(part.no, x); if (part.shown) return; part.shown = true; part.at = at; this.marks.sound ??= at; if (part.kind === "answer") this.marks.answerSound ??= at; this.a.emit("say", { turn: this.no, text: part.text, kind: part.kind, source: part.source, at, times: this.times(), progress: () => this.progress(part) }); }
  // How much of a part has been heard, 0 to 1. Until all of its sound is there, the length is estimated from the text.
  progress(p) { const sec = p.samples / 48000, whole = p.whole ? sec : Math.max(sec, p.text.length * 0.065); return whole ? Math.min(1, this.playback.heard(p.no) / whole) : 0; }
  release() { this.released = true; for (const [p, x] of this.held.splice(0)) this.play(p, x); this.confirmed.set(true); }
  heardAnswer() {
    const out = [];
    for (const p of this.parts) {
      if (p.kind !== "answer") continue; const whole = p.samples / 48000, r = whole ? this.playback.heard(p.no) / whole : 0; if (r >= 0.97) { out.push(p.text); continue; }
      const cut = r > 0.1 ? p.text.slice(0, Math.floor(p.text.length * r)) : ""; const s = cut.slice(0, cut.lastIndexOf(" ") < 0 ? cut.length : cut.lastIndexOf(" ")).trim(); if (s) out.push(s + "…"); break;
    }
    return out.join(" ");
  }
  // Milliseconds from the last voiced frame; tokens: thought before the answer; speed: tokens per second, as the engine reports it
  times() { const o = { route: this.route, tokens: this.tokens, speed: this.speed, confirmed: Math.round(this.confirmedAt - this.lastVoiced) }; for (const [k, v] of Object.entries(this.marks)) o[k] = Math.round(v - this.lastVoiced); return o; }
}
