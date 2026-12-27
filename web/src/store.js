// The model files, kept in the browser's private file system (OPFS). Partial downloads continue where they stopped.
export const MODELS = {                                       // files of seda-live-v1 that the browser needs, with their sizes
  "config.json": 2783, "asr/seda-v0.2-q8.gguf": 76504288, "asr/seda-lm-q8.gguf": 22080096, "formatter/formatter-q8.gguf": 31190400, "formatter/tokenizer.json": 766143,
  "router/router.json": 429, "router/router.safetensors": 18636, "tts/ema-lightning-f32.gguf": 34226016, "vad/silero_vad_v6.3.onnx": 1250932,
  "talker/talker-lora-f16.gguf": 193294464, "gemma/gemma-4-e2b-it-Q4_K_M.gguf": 3427874880,
};
export const VISION = { "gemma/mmproj-gemma-4-e2b-it-vision-Q8_0.gguf": 227218368 };   // optional: lets the Reasoner see images
const ROOT = "seda-live-models", flat = (name) => name.replaceAll("/", "__");

export class ModelStore {
  // base: folder URL of the files  version: changing it downloads everything again and removes the old files
  constructor({ base, version = "v1", vision = false }) { Object.assign(this, { base: base.replace(/\/?$/, "/"), version, vision }); }
  get files() { return this.vision ? { ...MODELS, ...VISION } : MODELS; }
  get total() { return Object.values(this.files).reduce((a, b) => a + b); }
  async folder(create = false) { const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(ROOT, { create: true }); return root.getDirectoryHandle(this.version, { create }); }
  async sizes() {
    const have = {}; let dir; try { dir = await this.folder(); } catch { return have; }
    for (const name of Object.keys(this.files)) try { have[name] = (await (await dir.getFileHandle(flat(name))).getFile()).size; } catch {}
    return have;
  }
  // { have, total, complete } in bytes
  async status() { const have = Object.values(await this.sizes()).reduce((a, b) => a + b, 0); return { have, total: this.total, complete: have === this.total }; }
  // onProgress({ have, total }). Rejects with AbortError when signal aborts; what has arrived stays.
  async download({ onProgress, signal } = {}) {
    signal?.throwIfAborted(); await navigator.storage.persist?.(); const sizes = await this.sizes();
    const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(ROOT, { create: true }), old = []; for await (const name of root.keys()) if (name !== this.version) old.push(name);
    for (const name of old) await root.removeEntry(name, { recursive: true }); await this.folder(true);
    const worker = new Worker(new URL("./store-worker.js", import.meta.url), { type: "module" });
    try {
      await new Promise((ok, no) => {
        const stop = () => worker.postMessage("stop"); signal?.addEventListener("abort", stop, { once: true });
        worker.onerror = (e) => no(Error(e.message)); worker.onmessage = ({ data }) => { if (data.done) ok(); else if (data.error) no(signal?.aborted ? signal.reason : Object.assign(Error(data.error), { code: data.code })); else onProgress?.({ have: data.have, total: this.total }); };
        worker.postMessage({ path: [ROOT, this.version], have: sizes, files: Object.entries(this.files).map(([name, bytes]) => ({ name, bytes, url: new URL(name, new URL(this.base, location.href)).href, file: flat(name) })) });
      });
    } finally { worker.terminate(); }
  }
  async file(name) { return (await (await this.folder()).getFileHandle(flat(name))).getFile(); }
  // Bytes on this device: used by this version, and extra: other versions and files that this version does not know
  async usage() { const { used, extra } = await this.survey(); return { used, extra: extra.reduce((a, e) => a + e.bytes, 0) }; }
  async removeExtra() { for (const { dir, name } of (await this.survey()).extra) await dir.removeEntry(name, { recursive: true }); }
  async survey() {
    const size = async (h) => { if (h.kind === "file") return (await h.getFile()).size; let n = 0; for await (const e of h.values()) n += await size(e); return n; };
    const root = await (await navigator.storage.getDirectory()).getDirectoryHandle(ROOT, { create: true }), known = new Set(Object.keys({ ...MODELS, ...VISION }).map(flat)), extra = []; let used = 0;
    for await (const v of root.values()) {
      if (v.name !== this.version || v.kind === "file") { extra.push({ dir: root, name: v.name, bytes: await size(v) }); continue; }
      for await (const f of v.values()) { const bytes = await size(f); if (known.has(f.name)) used += bytes; else extra.push({ dir: v, name: f.name, bytes }); }
    }
    return { used, extra };
  }
  async remove() { await (await navigator.storage.getDirectory()).removeEntry(ROOT, { recursive: true }).catch(() => {}); }
}
