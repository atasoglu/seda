// From microphone frames to turns. Port of canli-demo/sayfa/demo.js; frames are 512 samples at 16 kHz.
export const FRAME = 512, FRAME_MS = 32, RATE = 16000;
const START = 0.5, STAY = 0.35, STRONG = 0.8, PRE_ROLL = 14, LONGEST = 28000 / FRAME_MS, CHUNK = 8, SHORT_MS = 1200, SURE = 0.5, MIN_MS = 200;

export class Silero {                                        // ort: onnxruntime-web, passed in so that the library does not depend on it
  static async load(ort, model) { const s = new Silero(); s.ort = ort; s.session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] }); s.rate = new ort.Tensor("int64", BigInt64Array.from([16000n])); s.reset(); return s; }
  reset() { this.state = new this.ort.Tensor("float32", new Float32Array(256), [2, 1, 128]); this.tail = new Float32Array(64); }
  async probability(frame) {
    const x = new Float32Array(576); x.set(this.tail); x.set(frame, 64); this.tail = frame.slice(-64);
    const r = await this.session.run({ input: new this.ort.Tensor("float32", x, [1, 576]), state: this.state, sr: this.rate }); this.state = r.stateN; return r.output.data[0];
  }
}

// echo: the browser removes what the page itself plays, so that the assistant does not hear itself from the loudspeaker (checked in Chrome: Web Audio output is
// included, about 60 dB after a few seconds). Its noise and level filters did not change what the recognizer writes.
export async function openMicrophone(onFrame, { deviceId, echo = true, onLost } = {}) {
  const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: echo, noiseSuppression: true, autoGainControl: true, channelCount: 1, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) } }); media.getAudioTracks()[0].onended = () => onLost?.();
  const context = new AudioContext({ sampleRate: RATE }); await context.audioWorklet.addModule(new URL("./frames-worklet.js", import.meta.url));
  const node = new AudioWorkletNode(context, "frames", { numberOfOutputs: 0 }); node.port.onmessage = (e) => onFrame(e.data); context.createMediaStreamSource(media).connect(node);
  return { close() { node.port.onmessage = null; media.getTracks().forEach((t) => t.stop()); return context.close(); } };
}

// Decides when speech starts, pauses and ends. No audio device, no clock of its own: push(frame, time, probability, busy).
// on.start({ interrupting, first, at })  on.duck(bool)                      first: time of the first voiced frame
// on.brief(frames)                       a sound too short to interrupt: perhaps "dur"
// on.speech(frames, first)               every 256 ms while speaking
// on.prepare({ rest, score, voicedMs })  a pause: the turn may be over; rest: frames not yet given to on.speech
// on.resume()                            it was not over
// on.end({ rest, score, lastVoiced })    on.discard(reason)
export class TurnDetector {
  constructor(on, { silence = 500, interrupt = 300, prepare = 192 } = {}) { Object.assign(this, { on, silence, interrupt, prepareAfter: prepare }); this.reset(); }
  reset() { Object.assign(this, { speaking: false, pre: [], voiced: [], strong: [], ducked: false, asked: false, preparing: false, frames: [], sent: 0 }); }
  // After a "dur": forget it, but keep what came since, which may be the start of a question
  forgetBrief() { const n = this.asked ? this.since : 0, keep = (x) => (n ? x.slice(-n) : []), { pre, voiced, strong } = this; this.reset(); Object.assign(this, { pre: keep(pre), voiced: keep(voiced), strong: keep(strong) }); }
  push(frame, at, p, busy) {
    const on = this.on, voice = p > (this.speaking ? STAY : START), need = Math.ceil(this.interrupt / FRAME_MS);
    if (!this.speaking) {
      this.since++; this.pre.push(frame); if (this.pre.length > PRE_ROLL + this.interrupt / FRAME_MS) this.pre.shift();
      this.voiced.push(voice ? at : 0); this.strong.push(p > STRONG); if (this.voiced.length > need + 4) { this.voiced.shift(); this.strong.shift(); }
      const n = this.voiced.filter(Boolean).length, enough = busy ? this.strong.filter(Boolean).length >= need : n >= 3;
      if (busy && n >= 3 && !this.ducked) { this.ducked = true; on.duck?.(true); }           // turn the voice down at once, stop it if speech goes on
      if (this.ducked && busy && !this.asked && this.voiced.slice(-3).every((v) => !v)) { this.asked = true; this.since = 0; on.brief?.(this.pre.slice()); }
      if (this.ducked && n === 0) { this.ducked = this.asked = false; on.duck?.(false); }
      if (!enough || !voice) return;
      const first = this.voiced.find(Boolean);
      Object.assign(this, { speaking: true, frames: this.pre, pre: [], voicedN: n, score: n * p, voiced: [], strong: [], quiet: 0, lastVoiced: at, ducked: false, asked: false, sent: 0 });
      on.start?.({ interrupting: !!busy, first, at }); return;
    }
    this.frames.push(frame);
    if (this.frames.length - this.sent >= CHUNK) { on.speech?.(this.frames.slice(this.sent), voice); this.sent = this.frames.length; }
    if (voice) { this.voicedN++; this.score += p; this.quiet = 0; this.lastVoiced = at; if (this.preparing) { this.preparing = false; on.resume?.(); } } else this.quiet += FRAME_MS;
    const ms = this.voicedN * FRAME_MS, info = () => ({ rest: this.frames.slice(this.sent), score: this.score / this.voicedN, voicedMs: ms, lastVoiced: this.lastVoiced });
    if (!this.preparing && this.quiet === this.prepareAfter && this.quiet < this.silence && ms >= MIN_MS) { this.preparing = true; on.prepare?.(info()); }
    if (this.quiet < this.silence && this.frames.length <= LONGEST) return;
    const i = info(), prepared = this.preparing; this.reset();
    if (ms <= SHORT_MS && i.score < SURE) return on.discard?.("uncertain");
    if (ms < MIN_MS) return on.discard?.("short");
    on.end?.({ ...i, prepared });
  }
}
export function join(frames) { const x = new Float32Array(frames.reduce((n, f) => n + f.length, 0)); let i = 0; for (const f of frames) { x.set(f, i); i += f.length; } return x; }
