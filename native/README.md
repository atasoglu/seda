# Engine libraries of sedalib.live

sedalib downloads these libraries for Windows and Linux (x86-64, glibc 2.27 or newer) by itself. This folder is for building them again.

| Library | What it is | Source | License |
| --- | --- | --- | --- |
| `llama`, `mtmd`, `ggml*` | [llama.cpp](https://github.com/ggml-org/llama.cpp) b1b770d with `llama.cpp.patch` (a LoRA scale per sequence; cells of the sliding window that sequences share are used again once all of them have moved on) and `llama.cpp-gemma4-prompt.patch` (faster prompts) | llama.cpp | MIT |
| `tb` | One Gemma, one context, shared batches, prompt cache | `tb.cpp` | Apache-2.0 |
| `seda` | Speech recognition | `../web/native/seda.cpp` | Apache-2.0, encoder graph adapted from CrispASR (MIT) |
| `ema` | Voice | `../web/native/ema.cpp` | Apache-2.0 |
| `bicim` | Digits, punctuation and casing | `../web/native/formatter.cpp` | Apache-2.0 |

llama.cpp also contains miniaudio (public domain or MIT-0) and stb_image (public domain or MIT). The license texts are in [`licenses`](licenses). NVIDIA's CUDA libraries are not included: `pip install "sedalib[live]"` gets them from NVIDIA's packages on PyPI.

## Build

You need CMake, Ninja, a C++17 compiler (GCC 11 for the Linux libraries, on Ubuntu 18.04 so that they run on old systems) and, for the graphics card, the CUDA Toolkit 12.8.

```bash
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout b1b770d90d94cad9e9ea5b993bdbc383a522fb28
git -C llama.cpp apply "$PWD/native/llama.cpp.patch"
git -C llama.cpp apply "$PWD/native/llama.cpp-gemma4-prompt.patch"

cmake -S native -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA="$PWD/llama.cpp" -DSEDA_CUDA=ON
cmake -S native -B build-avx512 -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA="$PWD/llama.cpp" -DSEDA_CPU=avx512
cmake --build build-cuda --target tb seda ema bicim
cmake --build build-avx512 --target seda ema bicim
python native/pack.py build-cuda build-avx512 engine/win-x64  # or engine/linux-x64
```

`engine/win-x64` is then the folder for `SEDA_LIVE_NATIVE`. The libraries that depend on the processor are in it twice, in `avx2` and `avx512`; sedalib picks one. `pack.py` also writes the checksums to `src/sedalib/live/engine.json`: raise `version` there when the libraries change, because a published version is never replaced. File names of the build machine end up in the libraries, so build in a neutral folder before you publish them.

`llama.cpp-gemma4-prompt.patch` is llama.cpp's own commit [1848628](https://github.com/ggml-org/llama.cpp/pull/32342), unchanged. Drop it once the llama.cpp version above contains it. It touches only the graph of Gemma 4: the last 20 of the 35 layers keep nothing in memory, so they are computed only for the tokens whose output is needed.

## Compare

```bash
python native/compare.py --new engine/win-x64  # against the published libraries
```

It plays the same questions to the old and the new libraries, with `embeddings_on_disk` off and on, and prints memory, start-up, speed, first sound and answer times, with a cold and a warm disk cache.

## Check

`check/prompt_cache.py` compares the engine with and without its prompt cache: generated text, router scores and prompt tokens read. It needs no graphics card (build without `SEDA_CUDA`) and no download: `check/tiny_model.py` writes a small model with random weights that has Gemma's tokenizer and KV cache. Its text means nothing, but it changes when a prompt is read wrongly.

```bash
python native/check/tiny_model.py llama.cpp path/to/seda-live-v1/config.json tiny
for x in turns fuzz long two small; do python native/check/prompt_cache.py tiny build/bin $x; done
```

`check/speed.py` times the text side of a turn with the real model.
