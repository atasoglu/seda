// Checks that need no model files. Those of the audio module are skipped until it is built.
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";
import { itn } from "../src/recognized-text.js";
import { isNotSpeech, isSmallTalk, isStop, isStopRemainder } from "../src/rules.js";
import { alphabet, splitSentences, tidy, VOCAB } from "../src/speech.js";
import { ModelStore, MODELS, VISION } from "../src/store.js";

test("small talk is told from questions", () => {
  for (const s of ["Merhaba", "Nasılsın?", "Teşekkür ederim."]) assert.equal(isSmallTalk(s), true, s);
  for (const s of ["Türkiye'nin başkenti neresi?", "On iki kere on iki kaç eder?"]) assert.equal(isSmallTalk(s), false, s);
});

test("stop words count only when nothing else is said", () => {
  for (const s of ["Dur.", "Sus", "Tamam yeter"]) assert.equal(isStop(s), true, s);
  for (const s of ["Dur bir de şunu sorayım", "Durum nedir?"]) assert.equal(isStop(s), false, s);
  assert.equal(isStopRemainder("artık"), true);
});

test("silence is not speech", () => assert.equal(isNotSpeech("", 1), true));

test("number words become digits", () => assert.match(itn("yüz yirmi üç elma"), /123/));

test("text for the voice has only letters it knows", () => {
  const known = new Set(VOCAB);
  for (const c of alphabet("Çığ, İzmir'de ŞÖYLE düştü: 100% €")) assert.ok(known.has(c), c);
  assert.equal(tidy("**Merhaba**  dünya"), "Merhaba dünya");
  assert.equal([...splitSentences("Merhaba. Nasılsınız?")].flat().join("").includes("Merhaba."), true);
});

test("the store asks for the image encoder only with vision", () => {
  const size = (o) => Object.values(o).reduce((a, b) => a + b);
  assert.equal(new ModelStore({ base: "x" }).total, size(MODELS));
  assert.equal(new ModelStore({ base: "x", vision: true }).total, size(MODELS) + size(VISION));
});

const audio = new URL("../build/audio.mjs", import.meta.url);
test("the audio module loads and has all functions", { skip: !existsSync(audio) }, async () => {
  const { default: factory } = await import(audio);
  const module = await factory({ threads: 0 });
  for (const f of ["seda_yukle", "seda_ver", "bicim_yukle", "bicim_kos", "ema_yukle", "ema_coz", "audio_pool"]) assert.equal(typeof module["_" + f], "function", f);
});
