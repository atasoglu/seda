registerProcessor("frames", class extends AudioWorkletProcessor {
  constructor() { super(); this.b = new Float32Array(512); this.n = 0; }
  process([input]) { for (const v of input[0] ?? []) { this.b[this.n++] = v; if (this.n === 512) { this.port.postMessage(this.b); this.b = new Float32Array(512); this.n = 0; } } return true; }
});
