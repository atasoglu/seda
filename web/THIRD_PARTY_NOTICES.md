# Third-party notices

The full license texts are in `licenses/`, and those of normalizer-tr in `vendor/normalizer-tr/`.

| Software | Where it is used | License | Text |
|---|---|---|---|
| [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) | `vendor/wllama/wllama.wasm`, `build/audio.wasm` | MIT | `llama.cpp.txt` |
| [wllama](https://github.com/ngxson/wllama) 4.1.0 | `vendor/wllama/` | MIT | `wllama.txt` |
| [CrispASR](https://github.com/CrispStrobe/CrispASR) | the encoder graph in `native/seda.cpp` is adapted from it | MIT | `CrispASR.txt` |
| [Dawn, emdawnwebgpu](https://dawn.googlesource.com/dawn) | `vendor/wllama/wllama.wasm` | BSD-3-Clause | `dawn.txt` |
| [Emscripten](https://github.com/emscripten-core/emscripten) runtime | both modules | MIT or NCSA | `emscripten.txt` |
| [musl](https://musl.libc.org) | both modules | MIT | `musl.txt` |
| [JSON for Modern C++](https://github.com/nlohmann/json) | `vendor/wllama/wllama.wasm` | MIT | `nlohmann-json.txt` |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | in the source tree of llama.cpp | MIT | `cpp-httplib.txt` |
| [Wuffs](https://github.com/google/wuffs) | image decoding in `vendor/wllama/wllama.wasm` | Apache-2.0 or MIT | `wuffs.txt` |
| [miniaudio](https://miniaud.io) | in the source tree of llama.cpp | public domain or MIT-0 | |
| [onnxruntime-web](https://github.com/microsoft/onnxruntime) 1.22.0 | `vendor/onnxruntime/` | MIT | `onnxruntime.txt` |
| [normalizer-tr](https://www.npmjs.com/package/normalizer-tr) 0.11.1 | `vendor/normalizer-tr/` | Apache-2.0 | `vendor/normalizer-tr/LICENSE` |

Changed: llama.cpp is built with `native/wllama-llama.cpp.patch`, which includes [pull request 33955](https://github.com/ggml-org/llama.cpp/pull/33955). wllama's own sources are unchanged.

The recognizer's search follows the behaviour of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0) without using its code.

The page in `space/` also uses the typefaces Quicksand and Figtree (SIL Open Font License 1.1, `space/fonts/OFL.txt`).
