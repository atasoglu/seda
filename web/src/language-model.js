// Prompts are { text, files }: an image is a marker in the text and a JPEG in files. history: [user, answer, image?] per turn.
// The three uses of the one Gemma, on wllama: Talker (adapter on), Reasoner (thinking) and small talk. config: config.json of seda-live-v1
const END = 106, OPEN = "<|channel>", CLOSE = "<channel|>", SLOT = { talker: 0, reasoner: 1, smallTalk: 2 };   // 106: <turn|>
const COMMON = { stream: true, top_k: 64, top_p: 0.95, min_p: 0, typical_p: 1, repeat_penalty: 1, presence_penalty: 0, frequency_penalty: 0, dry_multiplier: 0, xtc_probability: 0,
  samplers: ["top_k", "top_p", "temperature"], preserved_tokens: [OPEN, CLOSE], cache_prompt: true };
// n_ctx_checkpoints: copies of the sliding window per slot, up to 6 MB each, to continue from an earlier point of the prompt. The default is 32, but a turn needs only the last ones.
export const LOAD = { n_ctx: 8192, n_parallel: 3, kv_unified: true, n_batch: 2048, n_ubatch: 512, n_ctx_checkpoints: 4, cache_idle_slots: false };
const IMAGE_RULE = " Kullanıcı sana bir görüntü gösteriyor. Sorduğu şey görüntüde yoksa ya da okunmuyorsa bunu açıkça söyle, uydurma.";
export const IMAGE_TOKENS = 280;
const turn = (role, text, before = "") => `<|turn>${role}\n${before}${text.trim()}<turn|>\n`, chat = (history, mark = () => "") => history.map(([u, a, image]) => turn("user", u, mark(image)) + turn("model", a)).join("");

export class LanguageModel {
  constructor(wllama, config, router) { Object.assign(this, { wllama, config, router, routed: new Map() }); }
  // on(text) gets each piece; on may return true to stop early. Rejects when signal aborts.
  async generate(prompt, { slot, adapter = 0, temperature = 0, seed = 0, max, signal, layer, onLayer, onStats }, on = () => {}) {
    signal?.throwIfAborted(); const own = new AbortController(), stop = () => own.abort(); signal?.addEventListener("abort", stop); let done = false;
    try {
      await this.complete(prompt, { ...COMMON, prompt: prompt.text ?? prompt, max_tokens: max, temperature, seed, id_slot: slot, lora: [{ id: 0, scale: adapter }], ...(layer === undefined ? {} : { layer_inp: layer, layer_inp_token: END }), abortSignal: own.signal,
        onData: (c) => { if (own.signal.aborted) return; if (c.layer_inp) onLayer?.(c.layer_inp); if (c.timings) onStats?.(c.timings); const t = c.choices?.[0]?.text; if (t && on(t)) { done = true; stop(); } } });
    } catch (e) { if (!done) { signal?.throwIfAborted(); throw e; } } finally { signal?.removeEventListener("abort", stop); }
    if (!done) signal?.throwIfAborted();
  }
  // wllama takes images only in chat messages; the engine behind it takes them with any prompt
  async complete({ files = [] }, options) {
    if (!files.length) return this.wllama.createCompletion(options);
    const { onData, abortSignal, ...body } = options, r = await this.wllama.proxy.wllamaAction("completion", { _name: "cmpl_req", is_chat: false, is_asr: false, data_json: JSON.stringify(body), files: files.map((f) => new Uint8Array(f)) });
    if (!r.success) throw Error("the model did not start"); return this.wllama.getResponse({ stream: true, onData, abortSignal }, true, r.req_id);
  }
  talkerPrompt(history, text) { return turn("system", this.config.talker.system_prompt) + chat(history.slice(-1)) + turn("user", text) + "<|turn>knowledge\n<sil><turn|>\n<|turn>model\n"; }
  // Only the newest image is kept in the prompt: each one takes IMAGE_TOKENS of the context
  reasonerPrompt(history, text, image) {
    const r = this.config.reasoner, past = history.slice(-12), shown = image ?? past.findLast((h) => h[2])?.[2], files = shown ? [shown] : [], mark = (x) => (x && x === shown ? this.wllama.mediaMarker : "");
    return { text: `<|turn>system\n<|think|>\n${r.system_prompt.trim()}${shown ? IMAGE_RULE : ""}<turn|>\n` + chat(past, mark) + turn("user", text, mark(image)) + "<|turn>model\n" + r.forced_prefix, files };
  }
  smallTalkPrompt(history, text) { return turn("system", this.config.small_talk.system_prompt) + chat(history.slice(-this.config.small_talk.history_turns)) + turn("user", text) + "<|turn>model\n"; }

  talk(history, text, signal, on) { return this.generate(this.talkerPrompt(history, text), { slot: SLOT.talker, adapter: this.config.talker.adapter_scale, temperature: this.config.talker.sampling.temperature, max: 60, signal }, on); }
  smallTalk(history, text, signal, on) { const c = this.config.small_talk; return this.generate(this.smallTalkPrompt(history, text), { slot: SLOT.smallTalk, temperature: c.sampling.temperature, max: c.max_tokens, signal }, on); }
  // Reads the Reasoner prompt and classifies the turn. The Reasoner then continues from the cache, so the reading is not wasted.
  async route(history, text, signal) {
    const prompt = this.reasonerPrompt(history, text); let r = this.routed.get(prompt.text); if (r) return r;                       // a cached prompt is not read again, so the layer would not come
    await this.generate(prompt, { slot: SLOT.reasoner, max: 1, signal, layer: this.router.layer, onLayer: (x) => { r = this.router.classify(x); } });
    if (r) { this.routed.set(prompt.text, r); if (this.routed.size > 50) this.routed.delete(this.routed.keys().next().value); } return r;
  }
  // on.thought(all so far, tokens), on.answer(piece). At the limit thinking is closed and the answer is written from what there is.
  async reason(history, text, signal, on, { seed = 0, image } = {}) {
    const r = this.config.reasoner, prompt = this.reasonerPrompt(history, text, image), options = { slot: SLOT.reasoner, temperature: r.sampling.temperature, seed, signal, onStats: (t) => { speed ??= t.predicted_per_second; } };
    let raw = "", thought = "", open = !!r.forced_prefix, n = 0, speed;
    const take = (t) => {
      raw += t;
      if (t.includes(CLOSE)) { const [a, b] = [t.slice(0, t.indexOf(CLOSE)), t.slice(t.indexOf(CLOSE) + CLOSE.length)]; thought += a; open = false; on.thought?.(thought, n, true); if (b) on.answer(b); return false; }
      if (t.includes(OPEN)) { open = true; return false; }
      if (!open) { on.answer(t); return false; }
      thought += t; n++; on.thought?.(thought, n, false); return n >= r.max_thinking_tokens;
    };
    await this.generate(prompt, { ...options, max: r.max_thinking_tokens + 400 }, take);
    if (!open || n < r.max_thinking_tokens) return { thinkingTokens: n, speed };
    open = false; on.thought?.(thought, n, true); await this.generate({ ...prompt, text: prompt.text + raw + "\n" + CLOSE }, { ...options, max: 400 }, (t) => { on.answer(t); }); return { thinkingTokens: n, speed, limited: true };
  }
  // Reads everything before the user's next words into the cache, while they are still speaking
  async prime(history, image) {
    const HERE = "\u0001", head = (p) => (p.text ? { ...p, text: head(p.text) } : p.slice(0, p.indexOf(HERE))), one = (prompt, slot, adapter = 0) => this.generate(head(prompt), { slot, adapter, max: 1 });
    await Promise.all([one(this.reasonerPrompt(history, HERE, image), SLOT.reasoner), one(this.talkerPrompt(history, HERE), SLOT.talker, this.config.talker.adapter_scale), one(this.smallTalkPrompt(history, HERE), SLOT.smallTalk)]);
  }
  // First use of every path, so that the first turn does not pay for it
  async warm() { await this.prime([]); await this.route([], "Merhaba"); await this.talk([], "Merhaba", undefined, () => true); await this.smallTalk([], "Merhaba", undefined, () => true); }
}
