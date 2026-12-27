// Puts the browser builds of the dependencies, with their licences, into vendor/. Run "npm install" and scripts/build-wllama.sh first.
// WLLAMA, ORT and NORMALIZER name other folders than those in node_modules.
import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";

const root = join(import.meta.dirname, ".."), modules = join(root, "node_modules"), vendor = join(root, "vendor");
const { WLLAMA = join(modules, "@wllama/wllama"), ORT = join(modules, "onnxruntime-web/dist"), NORMALIZER = join(modules, "normalizer-tr") } = process.env;

const files = {
  "wllama/wllama.js": join(WLLAMA, "esm/index.min.js"),
  "wllama/wllama.wasm": join(root, "build/wllama.wasm"),
  "wllama/LICENSE": join(root, "licenses/wllama.txt"),
  "onnxruntime/LICENSE": join(root, "licenses/onnxruntime.txt"),
};
for (const f of ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) files[`onnxruntime/${f}`] = join(ORT, f);
for (const f of ["index.mjs", "runtime.mjs", "generated", "LICENSE", "THIRD_PARTY_NOTICES.md", "licenses"]) files[`normalizer-tr/${f}`] = join(NORMALIZER, f);

const missing = Object.values(files).filter((f) => !existsSync(f));
if (missing.length) throw Error("missing:\n" + missing.join("\n"));
rmSync(vendor, { recursive: true, force: true });
for (const [to, from] of Object.entries(files)) {
  mkdirSync(dirname(join(vendor, to)), { recursive: true });
  cpSync(from, join(vendor, to), { recursive: true });
}
console.log("vendor/ is ready");
