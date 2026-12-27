// seda-live: a Turkish speech-to-speech model that thinks while it speaks, in the browser.
//
//   const store = new ModelStore({ base: "https://.../seda-live-v1/resolve/main" });
//   if (!(await missingOnThisDevice(store))) { await store.download({ onProgress }); const seda = await SedaLive.open({ store, onEvent }); await seda.listen(); }
//
// onEvent(type, detail): listening  partial { text }  user { turn, text, image }  say { turn, text, kind, source, times, progress() }  thought { turn, text, tokens, end }
//   done { turn, times }  interrupted { turn, ms }  stopped { turn }  not-speech  discarded  microphone-lost  error { message }
// source: talker, reasoner, small_talk or stall  times: milliseconds from the user's last voiced frame
import { AudioWorker } from "./client.js";
import { LanguageModel, LOAD, IMAGE_TOKENS } from "./language-model.js";
import { Router } from "./router.js";
import { Assistant } from "./assistant.js";
import { Silero, openMicrophone } from "./listening.js";
import { VISION } from "./store.js";
import { Wllama } from "../vendor/wllama/wllama.js";
export { ModelStore, MODELS, VISION } from "./store.js";
export { missingOnThisDevice } from "./device.js";

const vendor = (f) => new URL("../vendor/" + f, import.meta.url).href;
let ort; const loadOrt = () => (ort ??= new Promise((ok, no) => {                       // a classic script, it sets a global
  const s = document.createElement("script"); s.src = vendor("onnxruntime/ort.wasm.min.js"); s.onerror = () => no(Error("onnxruntime could not be loaded"));
  s.onload = () => { const o = globalThis.ort; o.env.wasm.numThreads = 1; o.env.wasm.wasmPaths = vendor("onnxruntime/"); ok(o); }; document.head.append(s);
}));
const meter = (analyser) => { const x = new Float32Array(analyser.fftSize); return () => { analyser.getFloatTimeDomainData(x); return Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length); }; };

export class SedaLive {
  // Call after a click: browsers start audio only then. timing: { silence, interrupt } in milliseconds
  static async open({ store, onEvent = () => {}, timing, threads = { ears: 2, voice: 4 } }) {
    const s = new SedaLive(), began = performance.now(); s.onEvent = onEvent; const text = async (n) => (await store.file(n)).text(), json = async (n) => JSON.parse(await text(n)), pack = async (o) => Object.fromEntries(await Promise.all(Object.entries(o).map(async ([k, n]) => [k, await store.file(n)])));
    s.context = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" }); s.context.resume();
    const out = s.context.createAnalyser(); out.fftSize = 1024; out.connect(s.context.destination); s.output = out; s.spoken = meter(out); s.heard = 0;
    s.ears = new AudioWorker(); s.voice = new AudioWorker(); s.wllama = new Wllama({ default: vendor("wllama/wllama.wasm") }, { skipVersionCheck: true }); s.wllama.setCompat(null);
    try {
      const config = await json("config.json");
      const [, , vad, router] = await Promise.all([
        pack({ "seda-v0.2-q8.gguf": config.asr.model, "seda-dil-q8.gguf": config.asr.language_model, "formatter-q8.gguf": config.formatter.model }).then(async (files) => s.ears.call("init", { job: "ears", files, tokenizer: await json(config.formatter.tokenizer), threads: threads.ears })),
        pack({ "ema-lightning-f32.gguf": config.tts.model }).then((files) => s.voice.call("init", { job: "voice", files, threads: threads.voice })),
        Promise.all([loadOrt(), store.file(config.vad.model).then((f) => f.arrayBuffer())]).then(([o, b]) => Silero.load(o, new Uint8Array(b))),
        Promise.all([store.file(config.router.weights).then((f) => f.arrayBuffer()), json(config.router.config)]).then(([w, c]) => new Router(w, c)),
        store.file("gemma/gemma-4-e2b-it-Q4_K_M.gguf").then(async (gemma) => s.wllama.loadModel([gemma, ...(store.vision ? [await store.file(Object.keys(VISION)[0])] : [])], { ...LOAD, ...(store.vision ? { image_min_tokens: IMAGE_TOKENS, image_max_tokens: IMAGE_TOKENS } : {}), lora_adapters: [{ blob: await store.file(config.talker.adapter), scale: 1 }], lora_init_without_apply: true })),
      ]);
      s.vision = store.vision; s.vad = vad; s.model = new LanguageModel(s.wllama, config, router); await s.model.warm();
      s.assistant = new Assistant({ ears: s.ears, voice: s.voice, model: s.model, output: out, emit: (t, d) => s.onEvent(t, d), timing: { silence: config.vad.end_of_turn_silence_ms, prepare: config.vad.prepare_after_silence_ms, ...timing } });
    } catch (e) { await s.close(); throw e; }
    s.openMs = performance.now() - began; return s;
  }
  // Frames of 512 samples at 16 kHz, classified one after the other however fast they come
  hear(frame) {
    const at = performance.now(); this.heard = Math.sqrt(frame.reduce((a, v) => a + v * v, 0) / frame.length);
    return (this.chain = (this.chain ?? Promise.resolve()).then(async () => this.assistant.push(frame, at, await this.vad.probability(frame))).catch((e) => this.assistant.fail(e)));
  }
  async listen({ deviceId, echo = true } = {}) {
    this.mute(); await this.context.resume(); this.vad.reset();
    const mic = await openMicrophone((f) => { if (this.microphone === mic) this.hear(f); }, { deviceId, echo, onLost: () => { if (this.microphone === mic) { this.mute(); this.onEvent("microphone-lost", {}); } } }); this.microphone = mic;
  }
  mute() { this.microphone?.close(); this.microphone = null; this.heard = 0; this.assistant.drop(); this.assistant.detector.reset(); }
  // Shows an image to the Reasoner with the next question. Needs a store with vision: true. Resolves when it has been read.
  async attachImage(blob) {
    if (!this.vision) throw Error("opened without vision"); const picture = await createImageBitmap(blob), k = Math.min(1, 1600 / Math.max(picture.width, picture.height)), c = new OffscreenCanvas(Math.max(1, Math.round(picture.width * k)), Math.max(1, Math.round(picture.height * k))), g = c.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height); g.drawImage(picture, 0, 0, c.width, c.height); picture.close();                              // upright, not larger than needed, no transparency
    await this.assistant.attach(await (await c.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer());
  }
  removeImage() { this.assistant.attach(null); }
  stopAnswer() { this.assistant.stop(); }
  // Silent and deaf, but the models and the conversation stay; listen() goes on
  pause() { this.assistant.leave(); this.mute(); }
  newChat() { this.assistant.clear(); }
  set silence(ms) { this.assistant.detector.silence = ms; }                                // how long a pause ends the turn
  // Bytes the page uses with its Workers, or null where the browser does not tell. Chrome takes about a minute.
  async memory() { return (await performance.measureUserAgentSpecificMemory?.().catch(() => null))?.bytes ?? null; }
  // Bytes on the graphics card. Browsers do not tell: this adds up what is loaded there (weights, adapter, cache, buffers).
  get graphicsMemory() { return 1.84e9 + (this.vision ? 0.3e9 : 0); }
  // off, waiting, listening, thinking or speaking
  get state() { const a = this.assistant; return a.detector.speaking ? "listening" : a.turn?.playback.playing ? "speaking" : a.busy ? "thinking" : this.microphone ? "waiting" : "off"; }
  // 0 to about 0.3: loudness of what is heard or said
  get level() { return this.state === "speaking" ? this.spoken() : this.heard; }
  async close() { if (this.assistant) { this.mute(); this.assistant.clear(); } this.ears.close(); this.voice.close(); await this.wllama.exit().catch(() => {}); await this.context.close().catch(() => {}); }
}
