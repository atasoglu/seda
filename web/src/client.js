// Page side of worker.js
export class AudioWorker {
  constructor() { this.w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" }); this.n = 0; this.wait = new Map(); this.w.onerror = (e) => console.error("worker", e.message, e.filename, e.lineno);
    this.w.onmessage = ({ data }) => { const p = this.wait.get(data.id); if (data.audio) return p.onAudio?.(data.audio); this.wait.delete(data.id); data.error ? p.no(Error(data.error)) : p.ok(data.done); }; }
  close() { this.w.terminate(); for (const p of this.wait.values()) p.no(Error("closed")); this.wait.clear(); }
  call(op, args = {}, onAudio) { return new Promise((ok, no) => { const id = ++this.n; this.wait.set(id, { ok, no, onAudio }); this.w.postMessage({ id, op, ...args }); }); }
}
