// One Worker per job, each with its own copy of the module, so listening and speaking can overlap.
// {op:"init", job:"ears"|"voice", files:{name:Blob}, threads}   ears: feed/peek/finish/format/reset   voice: say/stop
import factory from "../build/audio.mjs";
import { Engines, Seda, FormatterModel, EmaModel } from "./engines.js";
import { Formatter } from "./recognized-text.js";
import { Voice, reader } from "./speech.js";
import { createNormalizer } from "../vendor/normalizer-tr/index.mjs";
import { mountBlobs } from "./files.js";
let engines, seda, stream, formatter, voice, turn = 0;
const tick = () => new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });
const ops = {
  async init({ job, files, tokenizer, threads }) {
    engines = await Engines.load({ factory, threads, mount: mountBlobs(files) });
    if (job === "ears") { seda = new Seda(engines); formatter = new Formatter(new FormatterModel(engines), tokenizer); formatter.format("bugün ankarada hava yirmi dört derece"); stream = seda.stream(); }
    else { voice = new Voice(new EmaModel(engines), reader(await createNormalizer())); for (const _ of voice.stream("Merhaba, nasılsınız?")); }
    return { mb: engines.bytes() / 2 ** 20 };
  },
  feed({ pcm }) { return { text: stream.feed(pcm) }; },
  peek() { const c = stream.copy(); try { return { text: c.finish() }; } finally { c.free(); } },
  // pcm: the last samples not yet fed. Works on a copy, so the stream can go on if speech continues.
  finish({ pcm }) { const t = performance.now(), c = stream.copy(); try { if (pcm?.length) c.feed(pcm); const text = c.finish(), m = performance.now(); return { text, written: formatter.format(text), ms: [m - t, performance.now() - m] }; } finally { c.free(); } },
  // a short sound by itself, apart from the running stream
  brief({ pcm }) { const s = seda.stream(); try { s.feed(pcm); return { text: s.finish() }; } finally { s.free(); } },
  format({ text }) { return { written: formatter.format(text) }; },
  reset() { stream.free(); stream = seda.stream(); return {}; },
  async say({ text, seed, id }) {
    const my = ++turn; let n = 0;
    for (const x of voice.stream(text, seed)) { const y = x.slice(); postMessage({ id, audio: y }, [y.buffer]); n += y.length; await tick(); if (my !== turn) break; }
    return { samples: n, stopped: my !== turn };
  },
  stop() { turn++; return {}; },
  memory() { return { mb: engines.bytes() / 2 ** 20 }; },
};
onmessage = async ({ data }) => { try { postMessage({ id: data.id, done: await ops[data.op](data) }); } catch (e) { postMessage({ id: data.id, error: String(e.stack ?? e) }); } };
