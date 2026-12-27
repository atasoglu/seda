// Small-talk router: softmax(x @ weight + bias) over a hidden state of the language model. Files: router.safetensors, router.json
export class Router {
  constructor(buffer, config) {
    const n = Number(new DataView(buffer).getBigUint64(0, true)), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, n)));
    const read = (k) => { const [a, b] = head[k].data_offsets; return new Float32Array(buffer.slice(8 + n + a, 8 + n + b)); };
    Object.assign(this, { config, weight: read("weight"), bias: read("bias"), layer: config.layer_input });
  }
  classify(x) {
    const S = this.bias.length, p = Array.from(this.bias); for (let i = 0; i < x.length; i++) for (let s = 0; s < S; s++) p[s] += x[i] * this.weight[i * S + s];
    const m = Math.max(...p), e = p.map((v) => Math.exp(v - m)), t = e.reduce((a, b) => a + b), scores = e.map((v) => v / t), { labels, thresholds, default: other } = this.config;
    return { label: scores[0] >= thresholds.chat ? labels[0] : other, scores: Object.fromEntries(labels.map((l, i) => [l, scores[i]])) };   // small_task is not enabled: such turns think
  }
}
