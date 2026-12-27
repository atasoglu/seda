// The page's side of a conversation that runs on the server: microphone frames go up, events and sound come down.
// Offers what app.js uses of the browser library's SedaLive, so that the page is the same.
import { Playback } from "./player.js";

const RATE = 16000;
const meter = (analyser) => { const x = new Float32Array(analyser.fftSize); return () => { analyser.getFloatTimeDomainData(x); return Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length); }; };
const toInt16 = (x) => Int16Array.from(x, (v) => Math.max(-1, Math.min(1, v)) * 32767);

export class SedaLive {
  static async open({ onEvent = () => {}, timing = {}, vision = false }) {
    const s = new SedaLive(), began = performance.now();
    Object.assign(s, { onEvent, turns: new Map(), current: 0, heard: 0, speaking: false, busy: false, microphone: null, vision: false });
    s.context = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" }); s.context.resume();
    const out = s.context.createAnalyser(); out.fftSize = 1024; out.connect(s.context.destination); s.output = out; s.spoken = meter(out);
    const address = new URL("../live", import.meta.url); address.protocol = address.protocol.replace("http", "ws"); address.search = location.search;
    s.socket = new WebSocket(address); s.socket.binaryType = "arraybuffer";
    await new Promise((ok, no) => { s.ready = ok; s.socket.onerror = () => no(Error("no connection")); s.socket.onclose = (e) => no(Error(e.reason || "closed")); s.socket.onmessage = (e) => s.receive(e.data); });
    s.socket.onclose = () => { s.mute(); if (!s.closed) onEvent("error", { message: "connection lost", lost: true }); };
    if (timing.silence) s.silence = timing.silence;
    if (vision) await s.loadVision();
    s.openMs = performance.now() - began; return s;
  }
  send(op, more = {}) { if (this.socket.readyState === 1) this.socket.send(JSON.stringify({ op, ...more })); }
  // Sound: [turn, part] as uint32, then 48 kHz int16. Everything else is JSON { type, ... }.
  receive(data) {
    if (typeof data !== "string") {
      const [n, part] = new Uint32Array(data, 0, 2), t = this.turns.get(n), pcm = new Int16Array(data, 8), x = Float32Array.from(pcm, (v) => v / 32768); if (!t || t.over) return;
      const p = t.parts.get(part), at = t.playback.push(part, x); p.samples += x.length;
      if (!p.shown) { p.shown = true; p.say.times.sound += Math.round(at - performance.now()); this.onEvent("say", { ...p.say, at, progress: () => this.progress(t, part) }); }
      return;
    }
    const { type, ...d } = JSON.parse(data), t = this.turns.get(d.turn);
    if (type === "ready") return this.ready();
    if (type === "vision" || type === "image") { const w = this.waiting; this.waiting = null; return d.ok ? w?.ok() : w?.no(Error(d.message)); }
    if (type === "listening") { this.speaking = true; this.onEvent(type, d); return; }
    if (type === "duck") return this.turns.get(this.current)?.playback.duck(d.on);
    if (["user", "not_speech", "discarded", "stopped"].includes(type)) this.speaking = false;
    if (type === "user") { this.current = d.turn; this.turns.set(d.turn, { number: d.turn, playback: new Playback(this.context, this.output), parts: new Map() }); this.busy = true; }
    if (type === "say") { t?.parts.set(d.part, { samples: 0, whole: false, say: d }); return; }
    if (type === "whole") { const p = t?.parts.get(d.part); if (p) p.whole = true; return; }
    if (type === "done") this.busy = false;
    if (type === "interrupted" || type === "stopped") { this.hush(t); if (type === "interrupted") this.speaking = true; }
    this.onEvent(type === "not_speech" ? "not-speech" : type, d);
  }
  // Stops the sound and tells the server how much of each part was played, so that the history keeps only that
  hush(t = this.turns.get(this.current)) {
    if (t && !t.over) { t.over = true; t.playback.stop(); this.send("heard", { turn: t.number, parts: Object.fromEntries([...t.parts.keys()].map((n) => [n, t.playback.heard(n)])) }); }
    this.busy = false;
  }
  ask(op, more) { return new Promise((ok, no) => { this.waiting = { ok, no }; this.send(op, more); }); }
  async loadVision() { if (!this.vision) await this.ask("vision"); this.vision = true; }
  // Shows an image to the Reasoner with the next question. Resolves when the server has read it.
  async attachImage(blob) {
    const picture = await createImageBitmap(blob), k = Math.min(1, 1600 / Math.max(picture.width, picture.height)), c = new OffscreenCanvas(Math.max(1, Math.round(picture.width * k)), Math.max(1, Math.round(picture.height * k))), g = c.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(picture, 0, 0, c.width, c.height); picture.close();
    const bytes = new Uint8Array(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer()); let s = ""; for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768));
    await this.ask("image", { data: btoa(s) });
  }
  removeImage() { this.send("image", { data: null }); }
  progress(t, part) { const p = t.parts.get(part), sec = p.samples / 48000, whole = p.whole ? sec : Math.max(sec, p.say.text.length * 0.065); return whole ? Math.min(1, t.playback.heard(part) / whole) : 0; }

  async listen({ deviceId, echo = true } = {}) {
    this.mute(); await this.context.resume();
    const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: echo, noiseSuppression: true, autoGainControl: true, channelCount: 1, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) } });
    const context = new AudioContext({ sampleRate: RATE }); await context.audioWorklet.addModule(new URL("./frames-worklet.js", import.meta.url));
    const node = new AudioWorkletNode(context, "frames", { numberOfOutputs: 0 }), mic = { close() { node.port.onmessage = null; media.getTracks().forEach((t) => t.stop()); context.close(); } };
    media.getAudioTracks()[0].onended = () => { if (this.microphone === mic) { this.mute(); this.onEvent("microphone-lost", {}); } };
    node.port.onmessage = ({ data }) => { this.hear(data); }; context.createMediaStreamSource(media).connect(node); this.microphone = mic;
  }
  hear(frame) { this.heard = Math.sqrt(frame.reduce((a, v) => a + v * v, 0) / frame.length); if (this.socket.readyState === 1) this.socket.send(toInt16(frame)); }
  mute() { this.microphone?.close(); this.microphone = null; this.heard = 0; this.speaking = false; this.send("mute"); }
  stopAnswer() { this.hush(); this.send("stop"); }
  pause() { this.hush(); this.send("pause"); this.mute(); }
  newChat() { this.hush(); this.send("new"); this.turns.clear(); this.speaking = false; }
  set silence(ms) { this.send("silence", { ms }); }
  get state() { return this.speaking ? "listening" : this.turns.get(this.current)?.playback.playing ? "speaking" : this.busy ? "thinking" : this.microphone ? "waiting" : "off"; }
  get level() { return this.state === "speaking" ? this.spoken() : this.heard; }
  async close() { this.closed = true; this.mute(); this.hush(); this.socket.close(); await this.context.close().catch(() => {}); }
}
