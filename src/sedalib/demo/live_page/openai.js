// The same page on OpenAI's own JavaScript library: everything goes through its Realtime connection to /v1/realtime.
// Not part of OpenAI's protocol: seda_role (who speaks) and seda.reasoning.* (the thoughts, asked for in session.update).
import OpenAI from "openai";
import { OpenAIRealtimeWebSocket } from "openai/realtime/websocket";
import { Playback } from "./player.js";

const RATE = 24000, MODEL = "seda-live-v1", ROLE = { talker: ["filler", "talker"], filler: ["filler", "stall"], reasoner: ["answer", "reasoner"], chat: ["answer", "small_talk"] };
const meter = (analyser) => { const x = new Float32Array(analyser.fftSize); return () => { analyser.getFloatTimeDomainData(x); return Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length); }; };
const toBase64 = (bytes) => { let s = ""; for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768)); return btoa(s); };
const fromBase64 = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));

export class SedaLive {
  static async open({ onEvent = () => {}, timing = {}, vision = false }) {
    const s = new SedaLive(), began = performance.now();
    Object.assign(s, { onEvent, turns: new Map(), count: 0, turn: null, heard: 0, speaking: false, busy: false, active: false, microphone: null, vision, silenceMs: timing.silence ?? 500 });
    s.context = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" }); s.context.resume();
    const out = s.context.createAnalyser(); out.fftSize = 1024; out.connect(s.context.destination); s.output = out; s.spoken = meter(out);
    const address = new URL("../v1", import.meta.url); address.protocol = address.protocol.replace("http", "ws");
    s.client = new OpenAI({ apiKey: "local-key", baseURL: address.href, dangerouslyAllowBrowser: true });      // our own server; the key is not a secret
    await s.connect(); s.openMs = performance.now() - began; return s;
  }
  async connect() {
    const rt = new OpenAIRealtimeWebSocket({ model: MODEL }, this.client); this.rt = null;
    await new Promise((ok, no) => {
      rt.on("error", (e) => { if (this.rt === rt) this.onEvent("error", { message: e.message }); else no(e); });
      rt.socket.addEventListener("open", () => rt.send({ type: "session.update", session: this.settings() }));
      rt.socket.addEventListener("close", () => { if (this.rt === rt && !this.closed) { this.mute(); this.onEvent("error", { message: "connection lost", lost: true }); } });
      rt.on("session.updated", () => ok());
      rt.on("event", (e) => { if (!this.rt || this.rt === rt) this.receive(e); });
    });
    this.rt = rt;
  }
  settings() { return { type: "realtime", audio: { input: { transcription: { model: "seda-v0.2" }, turn_detection: { type: "server_vad", silence_duration_ms: this.silenceMs } } }, seda: { reasoning: true } }; }
  send(event) { if (this.rt?.socket.readyState === 1) this.rt.send(event); }

  receive(e) {
    const t = this.turn;
    switch (e.type) {
      case "input_audio_buffer.speech_started": if (this.state === "speaking" || this.busy) { this.cut(); this.onEvent("interrupted", { turn: t.number }); } this.speaking = true; this.onEvent("listening", {}); break;
      case "input_audio_buffer.speech_stopped": this.speaking = false; this.ended = performance.now() - this.silenceMs; break;
      case "input_audio_buffer.cleared": this.speaking = false; this.onEvent("discarded", {}); break;
      case "conversation.item.input_audio_transcription.completed": this.said = e.transcript; break;
      case "response.created":
        this.turn = { number: ++this.count, playback: new Playback(this.context, this.output, RATE), parts: [], times: { confirmed: this.silenceMs }, ended: this.ended, thought: "" };
        this.turns.set(this.count, this.turn); this.busy = this.active = true; this.onEvent("user", { turn: this.count, text: this.said ?? "", image: !!this.shown }); this.shown = null; break;
      case "response.output_item.added": t.role = ROLE[e.item.seda_role] ?? ROLE.reasoner; break;
      case "response.output_audio_transcript.delta": t.parts.push({ item: e.item_id, samples: 0, text: e.delta.trim(), role: t.role }); break;      // one sentence, its sound follows
      case "response.output_audio.delta": this.play(t, new Int16Array(fromBase64(e.delta).buffer)); break;
      case "seda.reasoning.delta": t.times.thinking ??= performance.now() - t.ended; t.thought += e.delta; this.onEvent("thought", { turn: t.number, text: t.thought, end: false }); break;
      case "seda.reasoning.done": this.onEvent("thought", { turn: t.number, text: e.text, end: true }); break;
      case "response.done":
        this.busy = this.active = false; for (const p of t.parts) p.whole = true;
        if (e.response.status === "completed") this.onEvent("done", { turn: t.number, times: t.times });
        else if (!t.over) { this.cut(); this.onEvent("stopped", { turn: t.number }); }
    }
  }
  play(t, pcm) {
    if (t.over) return; const n = t.parts.length - 1, p = t.parts[n]; if (n) t.parts[n - 1].whole = true;
    const at = t.playback.push(n, Float32Array.from(pcm, (v) => v / 32768)); p.samples += pcm.length; if (p.shown) return; p.shown = true;
    const [kind, source] = p.role; t.times.sound ??= Math.round(at - t.ended); if (kind === "answer") t.times.answerSound ??= Math.round(at - t.ended);
    this.onEvent("say", { turn: t.number, text: p.text, kind, source, times: t.times, at, progress: () => { const sec = p.samples / RATE, whole = p.whole ? sec : Math.max(sec, p.text.length * 0.065); return whole ? Math.min(1, t.playback.heard(n) / whole) : 0; } });
  }
  // Stops the sound and tells the server, as OpenAI's protocol has it, how much of the item was heard
  cut() {
    const t = this.turn; this.busy = false; if (!t || t.over) return; t.over = true; t.playback.stop(); if (!t.parts.length) return;
    const heard = t.parts.map((_, n) => t.playback.heard(n)), last = Math.max(0, heard.findLastIndex((x) => x > 0)), item = t.parts[last].item;
    this.send({ type: "conversation.item.truncate", item_id: item, content_index: 0, audio_end_ms: Math.round(1000 * t.parts.reduce((a, p, n) => a + (p.item === item ? heard[n] : 0), 0)) });
  }

  async listen({ deviceId, echo = true } = {}) {
    this.mute(); await this.context.resume();
    const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: echo, noiseSuppression: true, autoGainControl: true, channelCount: 1, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) } });
    const context = new AudioContext({ sampleRate: RATE }); await context.audioWorklet.addModule(new URL("./frames-worklet.js", import.meta.url));
    const node = new AudioWorkletNode(context, "frames", { numberOfOutputs: 0 }), mic = { close() { node.port.onmessage = null; media.getTracks().forEach((t) => t.stop()); context.close(); } };
    media.getAudioTracks()[0].onended = () => { if (this.microphone === mic) { this.mute(); this.onEvent("microphone-lost", {}); } };
    node.port.onmessage = ({ data }) => this.hear(data); context.createMediaStreamSource(media).connect(node); this.microphone = mic;
  }
  hear(frame) {
    this.heard = Math.sqrt(frame.reduce((a, v) => a + v * v, 0) / frame.length);
    this.send({ type: "input_audio_buffer.append", audio: toBase64(new Uint8Array(Int16Array.from(frame, (v) => Math.max(-1, Math.min(1, v)) * 32767).buffer)) });
  }
  mute() { const on = this.microphone; on?.close(); this.microphone = null; this.heard = 0; this.speaking = false; if (on) this.send({ type: "input_audio_buffer.clear" }); }
  stopAnswer() { if (this.active) this.send({ type: "response.cancel" }); this.cut(); if (this.turn) this.onEvent("stopped", { turn: this.turn.number }); }
  pause() { this.stopAnswer(); this.mute(); }
  newChat() { this.cut(); this.turns.clear(); this.turn = null; this.speaking = this.active = false; const old = this.rt; this.connect().catch(() => this.onEvent("error", { message: "no connection", lost: true })); old?.close(); }   // a conversation is a connection
  async loadVision() { this.vision = true; }                                       // the server loads it with the first image
  async attachImage(blob) {
    const picture = await createImageBitmap(blob), k = Math.min(1, 1600 / Math.max(picture.width, picture.height)), c = new OffscreenCanvas(Math.max(1, Math.round(picture.width * k)), Math.max(1, Math.round(picture.height * k))), g = c.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(picture, 0, 0, c.width, c.height); picture.close();
    const data = toBase64(new Uint8Array(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer())), id = `image_${Date.now()}`, rt = this.rt;
    await new Promise((ok, no) => { const added = (e) => { if (e.item.id === id) end(ok); }, failed = (e) => end(() => no(e)), end = (f) => { rt.off("conversation.item.done", added); rt.off("error", failed); f(); }; rt.on("conversation.item.done", added); rt.on("error", failed);
      this.send({ type: "conversation.item.create", item: { id, type: "message", role: "user", content: [{ type: "input_image", image_url: `data:image/jpeg;base64,${data}` }] } }); });
    this.shown = id;
  }
  removeImage() { if (this.shown) this.send({ type: "conversation.item.delete", item_id: this.shown }); this.shown = null; }
  set silence(ms) { this.silenceMs = ms; this.send({ type: "session.update", session: this.settings() }); }
  get state() { return this.speaking ? "listening" : this.turn?.playback.playing ? "speaking" : this.busy ? "thinking" : this.microphone ? "waiting" : "off"; }
  get level() { return this.state === "speaking" ? this.spoken() : this.heard; }
  async close() { this.closed = true; this.mute(); this.cut(); this.rt?.close(); await this.context.close().catch(() => {}); }
}
