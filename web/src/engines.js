// Thin wrappers over the WebAssembly engines. Runs in a Worker (a page's main thread may not block) or in Node.
export class Engines {
  // mount(M) makes the model files readable and returns the folder they are in; see files.js
  static async load({ factory, threads = 2, poll = 50, mount, options = {} }) {
    const M = await factory({ threads: Math.max(0, threads - 1), ...options });
    const e = new Engines(); e.M = M; e.threads = threads;
    if (M._audio_pool(threads, poll)) throw Error("thread pool failed");
    e.dir = await mount(M);
    return e;
  }
  // The heap can move when it grows, so views are made fresh each time.
  f32(p, n) { return new Float32Array(this.M.wasmMemory.buffer, p, n); }
  i32(p, n) { return new Int32Array(this.M.wasmMemory.buffer, p, n); }
  bytes() { return this.M.wasmMemory.buffer.byteLength; }
  // Copies typed arrays in, calls f with their addresses, frees them. A number n reserves n 4-byte cells.
  with(args, f) {
    const p = args.map((a) => this.M._malloc(Math.max(4, 4 * (typeof a === "number" ? a : a.length))));
    try {
      args.forEach((a, i) => { if (a instanceof Float32Array) this.f32(p[i], a.length).set(a); else if (a instanceof Int32Array) this.i32(p[i], a.length).set(a); });
      return f(...p);
    } finally { p.forEach((x) => this.M._free(x)); }
  }
  open(name, call) { const h = call(`${this.dir}/${name}`); if (!h) throw Error(`could not load ${name}`); return h; }
}

export class Seda {
  constructor(e, { model = "seda-v0.2-q8.gguf", lm = "seda-dil-q8.gguf" } = {}) {
    this.e = e; const M = e.M;
    this.h = e.open(model, (p) => M.ccall("seda_yukle", "number", ["string", "number"], [p, e.threads]));
    this.lm = lm ? e.open(lm, (p) => M.ccall("seda_dil", "number", ["string"], [p])) : 0;
    this.tokens = Array.from({ length: 500 }, (_, i) => M.UTF8ToString(M._seda_soz(this.h, i)));
  }
  text(ids) { return Array.from(ids, (i) => this.tokens[i]).join("").replaceAll("▁", " ").trim(); }
  stream({ mode = 0, beam = 4 } = {}) { return new SedaStream(this, this.e.M._seda_ac(this.h, mode, beam, beam > 1 ? this.lm : 0)); }
  encode(features, dim, mode = 0) {
    const n = features.length / 80;
    return this.e.with([features, n * dim], (x, o) => { const k = this.e.M._seda_kodla(this.h, mode, x, n, o); return this.e.f32(o, k * dim).slice(); });
  }
  features(pcm) { return this.e.with([pcm], (x) => { const n = this.e.M._seda_ozellik(x, pcm.length, 0); return this.e.with([n * 80], (o) => { this.e.M._seda_ozellik(x, pcm.length, o); return this.e.f32(o, n * 80).slice(); }); }); }
}
class SedaStream {
  constructor(s, h) { this.s = s; this.h = h; }
  copy() { return new SedaStream(this.s, this.s.e.M._seda_kopya(this.h)); }       // try an ending while the original keeps listening
  feed(pcm, last = false) {
    const { e } = this.s;
    const n = e.with([pcm], (x) => e.M._seda_ver(this.h, x, pcm.length, last ? 1 : 0));
    if (n < 0) throw Error("seda could not compute");
    this.ids = e.with([n], (o) => { e.M._seda_al(this.h, o); return e.i32(o, n).slice(); });
    return this.s.text(this.ids);
  }
  finish() { return this.feed(new Float32Array(24000), true); }                      // 1.5 s of silence, as in sedalib
  free() { if (this.h) this.s.e.M._seda_birak(this.h); this.h = 0; }
}

export class FormatterModel {
  constructor(e, { model = "formatter-q8.gguf" } = {}) { this.e = e; this.h = e.open(model, (p) => e.M.ccall("bicim_yukle", "number", ["string", "number"], [p, e.threads])); }
  run(ids) { return this.e.with([ids, ids.length * 18], (x, o) => { if (this.e.M._bicim_kos(this.h, x, ids.length, o)) throw Error("formatter could not compute"); return this.e.f32(o, ids.length * 18).slice(); }); }
}

export class EmaModel {
  constructor(e, { model = "ema-lightning-f32.gguf" } = {}) { this.e = e; this.h = e.open(model, (p) => e.M.ccall("ema_yukle", "number", ["string", "number", "number", "number"], [p, 0, 0, e.threads])); }
  check(r) { if (r) throw Error("EMA could not compute"); }
  text(ids) { const L = ids.length; return this.e.with([ids, L * 224, L], (x, h, d) => { this.check(this.e.M._ema_metin(this.h, x, L, h, d)); return { h: this.e.f32(h, L * 224).slice(), dur: this.e.f32(d, L).slice() }; }); }
  latents(h, cg, fg, cw, fw, noise) { const T = fw.length; return this.e.with([h, cg, fg, cw, fw, noise, T * 64], (a, b, c, d, f, z, o) => { this.check(this.e.M._ema_ses(this.h, a, b, c, d, f, cw.length, T, z, o)); return this.e.f32(o, T * 64).slice(); }); }
  decode(lat) { const T = lat.length / 64; return this.e.with([lat, T * 1920], (x, o) => { this.check(this.e.M._ema_coz(this.h, x, T, o)); return this.e.f32(o, T * 1920).slice(); }); }
}
