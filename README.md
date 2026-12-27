![seda](https://raw.githubusercontent.com/atasoglu/seda/main/assets/banner.jpeg)

[![PyPI](https://img.shields.io/pypi/v/sedalib)](https://pypi.org/project/sedalib/)
[![CI](https://github.com/atasoglu/seda/actions/workflows/lint.yml/badge.svg?branch=main)](https://github.com/atasoglu/seda/actions/workflows/lint.yml)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/github/license/atasoglu/seda)](LICENSE)
[![ONNX](https://img.shields.io/badge/runtime-ONNX-005CED?logo=onnx&logoColor=white)](https://github.com/k2-fsa/sherpa-onnx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-FFD21E)](https://huggingface.co/atasoglu/seda-v0.2)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

Lightweight, low-latency Turkish speech models for real-time applications.

Seda aims to provide models that are small enough to run on a CPU (and low-cost GPUs), fast enough for live audio, accurate enough for production, and available for commercial use. `sedalib` is the Python package for running them. It ships streaming speech recognition (STT) on top of [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and speech synthesis (TTS) with onnxruntime.

## Contents

- [Models](https://github.com/atasoglu/seda#models)
- [New: seda-live-v1](https://github.com/atasoglu/seda#new-seda-live-v1)
- [Installation](https://github.com/atasoglu/seda#installation)
- [Quick start](https://github.com/atasoglu/seda#quick-start)
- [Streaming](https://github.com/atasoglu/seda#streaming)
- [Keywords](https://github.com/atasoglu/seda#keywords)
- [Modes](https://github.com/atasoglu/seda#modes)
- [Options](https://github.com/atasoglu/seda#options)
- [Speech synthesis](https://github.com/atasoglu/seda#speech-synthesis)
- [Demo](https://github.com/atasoglu/seda#demo)
- [Development](https://github.com/atasoglu/seda#development)
- [License](https://github.com/atasoglu/seda#license)

## Models

| Model | Task | Architecture | Params |
| --- | --- | --- | --- |
| [seda-live-v1](https://huggingface.co/atasoglu/seda-live-v1) | Speech to speech | Gemma 4 E2B with a Talker LoRA + seda-v0.2 + EMA Lightning | ~5B |
| [seda-v0.2](https://huggingface.co/atasoglu/seda-v0.2) | Streaming STT | Zipformer2 transducer + second pass | 66.1M |
| [seda-v0.2-tiny](https://huggingface.co/atasoglu/seda-v0.2-tiny) | Streaming STT | Zipformer2 transducer + second pass | 4.5M |
| [seda-v0.1](https://huggingface.co/atasoglu/seda-v0.1) | Streaming STT | Zipformer2 transducer | 66.1M |
| [seda-tts-v0.1](https://huggingface.co/atasoglu/seda-tts-v0.1) | TTS | VITS + BERT | 19.1M + 29.3M |

Accuracy on different kinds of audio is on the model cards. seda-v0.2-tiny is distilled from seda-v0.2 for slow CPUs, phones and the browser: its acoustic model is 7 MB, and it runs every mode with the same options (`Recognizer.from_pretrained("atasoglu/seda-v0.2-tiny")`).

seda-tts-v0.1 speaks Turkish in one synthetic voice, normally (8 emotions) or in a whisper (4). It starts speaking 80–150 ms after it gets the text and runs about 4.5× faster than real time on one CPU thread. See [Speech synthesis](#speech-synthesis) and the [model card](https://huggingface.co/atasoglu/seda-tts-v0.1) for samples.

## New: seda-live-v1

**A Turkish speech-to-speech model that thinks while it speaks.** You talk, and it usually starts to answer in under a second. While it is already talking, it works out the full answer.

[![Try it in your browser](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/demo.svg)](https://huggingface.co/spaces/atasoglu/seda-live-v1-webgpu)
[![Model on Hugging Face](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/model.svg)](https://huggingface.co/atasoglu/seda-live-v1)
[![Browser code](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/browser-code.svg)](https://github.com/atasoglu/seda/tree/main/web)
[![Python code](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/python-code.svg)](https://github.com/atasoglu/seda/tree/main/src/sedalib/live)

[![Browser: WebGPU](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/webgpu.svg)](https://www.w3.org/TR/webgpu/)
[![Base model: Gemma 4 E2B](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/gemma.svg)](https://huggingface.co/google/gemma-4-E2B-it)
[![Engine: patched llama.cpp](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/llama-cpp.svg)](https://github.com/ggml-org/llama.cpp)
[![API: subset of OpenAI Realtime](https://raw.githubusercontent.com/atasoglu/seda/main/assets/badges/openai-realtime.svg)](https://github.com/atasoglu/seda#in-python)

- **One model, three roles.** A single 4-bit Gemma 4 E2B talks (Talker), thinks (Reasoner) and chats (Chat).
- **Private.** Everything runs on your own device. Your voice never leaves it.
- **Nothing to install.** The browser version needs desktop Chrome or Edge and a graphics card with at least 4 GB of memory. The first visit downloads 3.8 GB.

### In Python

`sedalib.live` runs the same model on your own machine or server. Here the Talker and the Reasoner start at the same moment and share batches; in the browser the Reasoner starts slightly later.

You need Windows or Linux (Ubuntu 18.04 or newer, glibc 2.27) on x86-64, Python 3.11 or newer, and an NVIDIA graphics card with a current driver. The engine is built for GeForce 10 series and newer; we tested it on an RTX 5070. With the default settings the model takes about 2.1 GB of graphics memory and 3.5 GB of RAM.

```bash
pip install "sedalib[live]"  # about 1.3 GB on disk, mostly NVIDIA's CUDA libraries
python -m sedalib.demo.live  # the same page as the browser version, on http://127.0.0.1:7860
```

The first start downloads the model (3.8 GB) and the engine, a [patched llama.cpp](https://github.com/atasoglu/seda/tree/main/native) with our speech engines. On Windows you also need the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), which most computers already have.

Ubuntu 18.04 comes with an older Python, and one dependency has to be compiled there. [uv](https://docs.astral.sh/uv/) brings a newer Python:

```bash
sudo apt install build-essential ca-certificates
uv venv --python 3.12 && uv pip install "sedalib[live]"
uv run --no-project python -m sedalib.demo.live
```

From Python, with text:

```python
from sedalib.live import LiveModel

model = LiveModel.from_pretrained()
for event in model.reply("Bir saat kaç saniyedir?"):
    if event.kind in ("talker", "answer"):
        print(event.kind, event.text)
# talker Tabii, hemen kontrol ediyorum.
# answer Bir saat 3600 saniyedir.
```

The demo also serves a subset of the OpenAI Realtime API, so OpenAI's own libraries can talk to it (`pip install "openai[realtime]"`):

```python
import asyncio
from openai import AsyncOpenAI

client = AsyncOpenAI(api_key="local", base_url="http://127.0.0.1:7860/v1")


async def main():
    async with client.realtime.connect(model="seda-live-v1") as c:
        await c.session.update(
            session={"type": "realtime", "output_modalities": ["text"]}
        )
        content = [{"type": "input_text", "text": "Bir saat kaç saniyedir?"}]
        await c.conversation.item.create(
            item={"type": "message", "role": "user", "content": content}
        )
        await c.response.create()
        async for event in c:
            if event.type == "response.output_text.done":
                print(event.text)
            elif event.type == "response.done":
                break


asyncio.run(main())
```

Speech works the same way, as 24 kHz PCM.

- **Keep it local.** The server listens on 127.0.0.1 and does not check API keys. Do not expose it to the internet.
- **Realtime is a subset.** Tools, `semantic_vad`, G.711 and WebRTC are not supported and return an error. `seda_role` and the optional `seda.reasoning.*` events are our additions.
- **Short words.** While the assistant speaks, words shorter than about 0.3 s do not interrupt it, except stop words such as "dur".
- **It can be wrong.** The model is small. Check facts that matter.

## Installation

```bash
pip install sedalib
pip install "sedalib[format]"  # adds digits, punctuation and casing to the output
```

Python 3.10 or newer is required. The core package depends only on `sherpa-onnx` and `huggingface-hub`.

## Quick start

Transcribe a complete waveform. `read_wav` loads a 16-bit PCM WAV file as mono float samples in [-1, 1] together with its sample rate:

```python
from sedalib import Recognizer, read_wav

samples, sample_rate = read_wav("audio.wav")

recognizer = Recognizer.from_pretrained()  # downloads the model once and caches it
text = recognizer.transcribe(samples, sample_rate)
print(text)
```

Audio at other sample rates is resampled automatically.

## Streaming

For live audio, open a stream and feed it small pieces as they arrive. `accept` returns the current partial transcript, and `is_endpoint` turns true when the speaker pauses. `end_utterance` returns the final text and starts the next utterance.

```python
stream = recognizer.stream()

for chunk in microphone_chunks():  # e.g. 100 ms of audio at a time
    partial = stream.accept(chunk, sample_rate=16000)
    print(partial)

    if stream.is_endpoint:
        print("final:", stream.end_utterance())
```

The end of speech is detected by Silero VAD after a 0.75 s pause (`endpoint_silence`). A shorter pause gives the final text sooner but splits slow speech; a `Stream` can change it while it runs, e.g. `stream.endpoint_silence = 0.3`. If your application already knows that the speaker stopped, for example with a push-to-talk button, call `end_utterance()` right away.

To keep accepting audio while the final text is computed, split the two steps: `stream.cut()` ends the utterance and returns it, and `utterance.finalize()` can run in another thread.

A single `Recognizer` can serve many streams at once, from different threads. Call `stream.finish()` at the end of the audio to flush the remaining frames and get the final text.

## Keywords

`KeywordSpotter` finds words or phrases in a file or a live stream, with the time and a confidence for each:

```python
from sedalib import KeywordSpotter

spotter = KeywordSpotter(recognizer, ["deneme", "bir", "iki", "üç"], min_confidence=0.5)

for d in spotter.find(samples, sample_rate):
    print(
        d.keyword, d.text, d.start, d.end, d.confidence
    )  # keyword, what was heard, seconds

stream = spotter.stream()
for chunk in microphone_chunks():
    for d in stream.accept(chunk, sample_rate=16000):  # at the end of each utterance
        print(d.keyword, d.start)
```

- **Matching:** on the final spoken-form words, as the model writes them ("Ankara'da" is "ankarada", numbers are words). The last word may carry Turkish suffixes, so "kamp" also finds "kampa" and "kampın" but not "kampanya". Stem changes are not covered: list "kitabı" too if "kitap" should find it. Short keywords can match other words this way ("at" finds "ata"); `suffixes=False` matches whole words only.
- **Confidence:** the probability that the words were recognized right, calibrated on held-out speech for seda-v0.2 and seda-v0.2-tiny: the `fast`, `balanced` and `accurate` modes, and `chunk=8` or `16` with or without `use_lm`. On FLEURS-TR test, transcribed one sentence at a time, it is off by about 2 points on average. Other setups and models give `None`, and `min_confidence` then keeps every match.
- **Latency:** a live detection arrives when the utterance ends, after the VAD's pause.

Every word of a transcript is available too: `recognizer.transcribe_words(samples, sample_rate)` and `utterance.words` return `Word(text, start, end, score, confidence)`.

## Modes

| Mode | Live text | Final text | WER | Final text after a pause | RTF |
| --- | --- | --- | --- | --- | --- |
| `fast` | 0.64 s chunks, greedy | the same | 9.38 | 0.32 s | 0.042 |
| `balanced` (default) | 1.28 s chunks, beam search + LM | the same | 7.26 | 0.37 s | 0.064 |
| `accurate` | 0.64 s chunks, greedy | second pass with full context, beam search + LM | 6.38 | 0.77 s | 0.137 |

- **WER:** FLEURS-TR test.
- **Final text after a pause:** median time from the end of speech, including the pause the VAD waits for: measured with `endpoint_silence=0.25` (the default pause is 0.75 s).
- **Speed:** RTF on one thread of an Intel Core 5 210H CPU, including the second pass.

The second pass of `accurate` runs in the background while the utterance is spoken, so most of its work is done when the speaker stops.

## Options

```python
Recognizer.from_pretrained(
    "atasoglu/seda-v0.2",  # Hugging Face repo id
    revision=None,  # pin a branch, tag or commit
    mode="balanced",  # "fast", "balanced" or "accurate"
    use_lm=None,  # override the mode: rescore with the language model
    two_pass=None,  # override the mode: decode each utterance again for the final text
    chunk=None,  # override the mode: 8, 16, 32 or 64 frames (0.16 to 1.28 s per streaming step)
    punctuate=False,  # digits, punctuation, casing and apostrophes in final texts (needs [format])
    num_threads=1,  # CPU threads per model
    vad=None,  # Silero VAD for the end of speech (default: if the model ships it)
    endpoint_silence=None,  # pause that ends an utterance, in s (default 0.75 with the VAD, 1.2 without)
)
```

`from_pretrained` downloads only the files the chosen options need. To load a model you have already downloaded, use `Recognizer("path/to/model_dir")`.

- **Faster end of speech:** a shorter pause gives the final text sooner, but splits sentences more often at short hesitations. With 0.15 s, the final text arrives after about 0.22 s (`fast`) and 0.27 s (`balanced`).
- **Threads:** `num_threads=2` makes `fast` and `balanced` about 15% faster. More threads do not help a single stream. To serve many users, give each stream one thread and run them in parallel: one recognizer scales to about 4× the throughput on 8 cores.
- **Formatter:** `punctuate=True` writes "Bugün Ankara'da hava 24 derece" instead of "bugün ankarada hava yirmi dört derece". `sedalib.itn` converts only the numbers and needs no extra.
- **Short chunks:** `chunk=8` or `16` react sooner (0.16 or 0.32 s steps) but cost more CPU per second of audio and are a little less accurate. On slow devices, prefer `chunk=16` with greedy search or the default 0.64 s.
- **seda-v0.1:** works with the `balanced` mode, with or without `use_lm`, and ends utterances with the 1.2 s silence rule. It does not have the files for `fast`, `accurate`, the short chunks, the VAD or the formatter.

## Speech synthesis

A seda VITS model (BERT text encoder, onnxruntime, no PyTorch) turns Turkish text into speech. Numbers, dates, currency and abbreviations are first written out in words with [normalizer-tr](https://pypi.org/project/normalizer-tr/) (Python 3.11 or newer; on 3.10 use `expand=False`).

```bash
pip install "sedalib[tts]"
```

```python
from sedalib import Synthesizer, write_wav

tts = Synthesizer.from_pretrained()  # atasoglu/seda-tts-v0.1, cached
wav = tts.synthesize("Bugün hava 24 derece.")
write_wav("out.wav", wav, tts.sample_rate)

# float32 chunks, play while the rest is decoded
for chunk in tts.stream("Merhaba, nasılsın?"):
    ...
```

`speaker`, `emotion`, `style`, `noise_scale`, `noise_scale_w` and `length_scale` change the voice. `Synthesizer("path/to/model_dir")` loads a local model. A model offers only the voices and styles it does well (`tts.speakers`, `tts.styles`); each style has its own emotions and settings (`tts.emotions_for(style)`, `tts.defaults_for(style)`), which are used unless you pass your own. Short sentences are read together, up to 120 characters, so the model pauses between them as in its training data. The voices are synthetic: label the audio as AI-generated, and credit [Ahenk TTS](https://huggingface.co/ozgurguler/ahenk-tts-tr) (CC BY 4.0), which made the training speech.

## Demo

A Gradio demo with live microphone streaming, file transcription, a control panel for all options and latency stats is available as an extra:

```bash
pip install "sedalib[demo,tts]"
python -m sedalib.demo.stt
python -m sedalib.demo.keywords  # keyword spotting: type keywords, speak, see matches with confidence
python -m sedalib.demo.tts  # speech synthesis; SEDA_TTS_MODEL=dir or repo id for another model
```

## Development

```bash
uv sync --all-extras
uv run prek install  # ruff lint and format hooks
uv run pytest  # tests that need a model are skipped
SEDA_TEST_MODEL=atasoglu/seda-v0.2,atasoglu/seda-v0.2-tiny,atasoglu/seda-v0.1 uv run pytest  # with models
SEDA_TEST_TTS_MODEL=atasoglu/seda-tts-v0.1 uv run pytest tests/test_synthesizer.py  # speech synthesis
```

## License

The code is released under Apache-2.0. The seda-v0.2 and seda-v0.2-tiny model files are CC BY-SA 4.0, because parts of their training data are share-alike: Khan Academy for the acoustic model, and Wikipedia for the language model and the formatter. The Silero VAD file shipped with the model is MIT. seda-tts-v0.1 is Apache-2.0; its BERT is MIT, and its training speech was made with Ahenk TTS (CC BY 4.0), which must be credited. Commercial use is allowed under these terms; see the model cards for details. seda-live-v1 combines several models; their licences are listed on [its page](https://huggingface.co/atasoglu/seda-live-v1).
