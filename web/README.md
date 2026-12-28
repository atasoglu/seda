# seda-live

A Turkish speech-to-speech model for the browser that thinks while it speaks. It listens, thinks and speaks on the visitor's computer; there is no server.

The models are in [atasoglu/seda-live-v1](https://huggingface.co/atasoglu/seda-live-v1): seda-v0.2 for speech recognition, one 4-bit Gemma 4 E2B that thinks while it already speaks, and EMA Lightning for the voice. They are downloaded once (3.8 GB) and stay on the device.

## Requirements

Chrome or Edge on a computer, with WebGPU and a graphics card with at least 4 GB of memory. The page needs about 3 GB of main memory.

## Installation

```bash
npm install seda-live
```

The package contains WebAssembly modules and Workers that find each other by path, so serve its folder as it is instead of bundling it, for example by copying `node_modules/seda-live` next to your page. The server must send two headers, because the audio models use threads:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

## Quick start

```html
<button id="start">Başla</button>
<script type="module">
  import { ModelStore, SedaLive, missingOnThisDevice } from "./seda-live/src/index.js";

  const store = new ModelStore({ base: "https://huggingface.co/atasoglu/seda-live-v1/resolve/main/" });

  document.getElementById("start").onclick = async () => {
    const missing = await missingOnThisDevice(store); // null, or what this browser lacks
    if (missing) return alert(missing);
    await store.download({ onProgress: ({ have, total }) => console.log(have / total) }); // continues where it stopped
    const seda = await SedaLive.open({
      store,
      onEvent: (type, detail) => {
        if (type === "user" || type === "say") console.log(type, detail.text);
      },
    });
    await seda.listen(); // asks for the microphone
  };
</script>
```

[example/index.html](example/index.html) is a complete page, and [space/](space) is the page of the Hugging Face Space.

## Use

| | |
|---|---|
| `seda.state` | `off`, `waiting`, `listening`, `thinking` or `speaking` |
| `seda.level` | loudness of what is heard or said |
| `seda.listen({ deviceId, echo })`, `seda.mute()` | open and close the microphone; `echo: false` turns the browser's echo cancellation off |
| `seda.stopAnswer()`, `seda.newChat()` | stop speaking, forget the conversation |
| `seda.pause()` | silent and deaf, but the models and the conversation stay; `listen()` goes on |
| `seda.silence = 700` | the pause in milliseconds that ends a turn, 500 by default |
| `seda.attachImage(blob)` | show a picture with the next question; needs `new ModelStore({ ..., vision: true })` |
| `seda.close()` | free everything |
| `store.usage()`, `store.removeExtra()`, `store.remove()` | space taken on the device, delete old versions, delete everything |

All events are listed at the top of [src/index.js](src/index.js).

## Building

On Linux or WSL, with curl, make, CMake, git, Python 3 and Node 22:

```bash
npm install
npm run build    # downloads the compilers and sources (about 1 GB), builds build/audio.wasm and build/wllama.wasm
npm run vendor   # collects the dependencies in vendor/
npm test
npm start        # http://127.0.0.1:8125, and /example/
npm run space    # the static Space in space/site/
```

`npm start` downloads the models from the Hub. `MODELS=folder npm start` takes them from a local copy of the model repository.

`/example/checkpoints.html` compares two numbers of context checkpoints (`LOAD` in [src/language-model.js](src/language-model.js)): memory of the page, tokens read and times over 18 turns.

| Folder | Content |
|---|---|
| `src/` | the library |
| `native/` | C++ sources of the audio engines and the llama.cpp patch |
| `scripts/` | build scripts and the local server |

The patch changes three things in the llama.cpp version that wllama 4.1.0 uses: WebGPU work is sent in larger groups ([PR 33955](https://github.com/ggml-org/llama.cpp/pull/33955)), each sequence of a batch can have its own LoRA scale, and the input of one layer can be read for the router.

## Licenses

The code is Apache-2.0. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the software in this package. Every model has [its own license](https://huggingface.co/atasoglu/seda-live-v1).
