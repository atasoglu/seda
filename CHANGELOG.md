# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.5.0] - 2026-12-28

### Added

- Live model: `sedalib.live` runs [seda-live-v1](https://huggingface.co/atasoglu/seda-live-v1), a Turkish speech-to-speech model that thinks while it speaks, on an NVIDIA graphics card under Windows and Linux. One Gemma 4 E2B serves the Talker and the Reasoner, which start at the same time and share batches. `LiveModel.from_pretrained()` answers text (and images), `LiveSession` holds a spoken conversation. Needs the new `live` extra; the engine libraries are downloaded from the model's repository and checked against checksums in the package.
- Live demo (`python -m sedalib.demo.live`): the page of the browser version with the models on the server, for speech and, optionally, images.
- A subset of the OpenAI Realtime API in the live demo, at `/v1/realtime`: text, 24 kHz speech, server VAD, interruption with `conversation.item.truncate`, images. Unsupported settings return an error. There is no API key check, so keep the server on your own computer.
- Prompt cache in the live engine: a prompt that begins like an earlier one is read only from where the two part, and the start of the newest conversation stays in memory for the Talker, the Reasoner and small talk. `LiveSession` reads the conversation while the user is still speaking (`LiveModel.prime()`), so only their words are left to read when they stop. The `done` event reports `prompt_read` and `prompt_reused` tokens. The kept starts take about 20 MB of graphics memory.
- The live engine computes the last 20 of Gemma's 35 layers only for the tokens whose output is needed (a commit of llama.cpp that our version does not have yet), so prompts are read faster.
- `embeddings_on_disk=True` for `LiveModel` and `LiveAssistant`: a table of 1.9 GB is not read ahead when the model is loaded, only the rows that are needed. Off by default. On Linux a `LiveModel` then takes 1.2 GB of memory instead of 3.0 GB; on Windows its memory stays the same and only the file cache of the system gets smaller. We measured no difference in speed on an SSD.
- The folder `native` holds the source of the engine libraries, the steps to build them, checks of the prompt cache (`native/check`) and a comparison of two builds on the same spoken questions (`native/compare.py`).

### Fixed

- The extras `format` and `tts` keep tokenizers below 1.0, which was released on 2026-12-15 without the methods sedalib uses: a fresh install of 1.4.2 with one of them fails.

## [1.4.2] - 2026-12-27

### Changed

- `Recognizer.from_pretrained` also requests the model's `config.json`, the file the Hugging Face Hub counts downloads by. Models without one load as before.

## [1.4.1] - 2026-12-12

### Fixed

- With the VAD, `Stream.is_endpoint` never became true after a short or quickly spoken word, whatever `endpoint_silence` was: the partial text stayed and the utterance did not end ([#2](https://github.com/atasoglu/seda/issues/2)). sherpa-onnx's Silero model kept its own 0.25 s onset (`min_speech_duration`), which came on top of sedalib's, so an utterance needed about 0.5 s of unbroken speech to start. Now the onset is sedalib's alone, and once the recognizer has heard words, a pause of `endpoint_silence` after their last change ends the utterance even if the VAD did not start one. It counts from when the text changed, not from where the word was spoken: the VAD can miss every window of such a word, so audio the recognizer has not decoded yet may still hold one. After such a word the endpoint therefore comes later than `endpoint_silence`, by the time the recognizer takes to output the text (about 1.4 s after the word in total with the default pause). Words cut from FLEURS dev that give text now all reach an endpoint (514 of 514 in the fast mode, 515 of 515 in balanced). Since short sounds now start an utterance too, a sound that is not a word (a cough, "hı") may give an endpoint whose final text is empty: skip empty texts, as `examples/streaming.py` does.
- A two-pass stream (the `accurate` mode) dropped right before the program ended could abort it (`terminate called without an active exception`, seen on Python 3.10) when audio of a new utterance was queued for the second pass: dropping the stream made the second pass decode it while Python shut down. Dropping a stream or calling `Stream.reset()` now discards that audio without decoding it.

## [1.4.0] - 2026-11-12

### Added

- Speech synthesis: `Synthesizer.from_pretrained("atasoglu/seda-tts-v0.1")` (or `Synthesizer(model_dir)`), `.synthesize(text)` and `.stream(text)` run a seda VITS model with onnxruntime (no PyTorch). It takes a speaker, an emotion and a style, offers only the voices, styles and emotions a model's `config.json` releases, and uses each style's own settings (`defaults_for`, `emotions_for`; a whisper needs more variation than normal speech). Short sentences are read together up to 120 characters, the longest the model was trained on, with a short pause between longer pieces. It decodes in chunks, so the first samples arrive after one BERT pass, the encoder and half a chunk. Numbers, dates, currency and abbreviations are first written out in words with [normalizer-tr](https://pypi.org/project/normalizer-tr/) (`expand=True`, Python 3.11 or newer). Needs the new `tts` extra.
- Speech synthesis demo (`python -m sedalib.demo.tts`; downloads seda-tts-v0.1, `SEDA_TTS_MODEL` picks a local directory or another repo): the audio plays on top in a waveform player, with the time to the first chunk and the RTF of each request; text, style and emotion below it (the speaker too when a model releases more than one), then one table of example sentences for the emotions and the whisper that sets the text, style and emotion together; the variation controls are under Advanced. A style switches to its own emotions and settings.
- `write_wav` writes mono float samples as a 16-bit PCM WAV file.

## [1.3.0] - 2026-11-07

### Added

- `Stream.endpoint_silence`: the pause that ends an utterance can be read and changed while the stream runs, for example from a setting in the application. It needs the VAD.
- Keyword spotting demo: a Pause slider (0.05 to 1.5 s, default 0.25 s) that works while recording; the real-time factor (RTF) of each match and of the session; the legend, the model link and the recording clock moved or restyled; the page is laid out around a centered main column. `SEDA_PACKET_SECONDS` sets how often the browser sends audio (default 0.05 s).

### Changed

- The default `endpoint_silence` with the VAD is 0.75 s, up from 0.25 s, because of the fix below: the pause that was effective in 1.2.0 was about 0.75 s (the hangover plus 0.25 s), so by default nothing changes. Measured on FLEURS dev, with the old and the new default, the VAD reports the end of speech 1.00 s and 0.98 s after it (median of 100 recordings) and single-word keyword recall of the fast and balanced modes is the same (0.796 and 0.859). Shorter pauses are now really shorter: 0.6 s reports the end after 0.83 s, 0.25 s after 0.48 s, at the price of recall: 0.780 and 0.847 at 0.6 s, 0.754 and 0.812 at 0.25 s. Pass `endpoint_silence` or set `Stream.endpoint_silence` to choose.

### Fixed

- `endpoint_silence` was not the pause it said: sherpa-onnx's Silero model keeps its own 0.5 s hangover (`min_silence_duration`), which was added to it. Now `endpoint_silence` is the whole pause.

## [1.2.0] - 2026-11-07

### Added

- Keyword spotting: `KeywordSpotter(recognizer, keywords).find(samples)` for files and `.stream()` for live audio return `Detection(keyword, text, start, end, score, confidence)`. Matching is on spoken-form words; the last word may carry Turkish suffixes ("kamp" finds "kampa", not "kampanya"). `min_confidence` (default 0.5) drops unsure detections.
- Word timestamps and confidence: `Recognizer.transcribe_words()` and `Utterance.words` return `Word(text, start, end, score, confidence)` in spoken form. Times count from the start of the stream across `cut()`. `confidence` is the probability that the word is right, calibrated per decoding setup on held-out speech; it is `None` for models without a `calibration.json` or for a setup it does not cover. seda-v0.2 and seda-v0.2-tiny cover the `fast`, `balanced` and `accurate` modes and the 0.16 and 0.32 s chunks (`chunk=8` and `16`), with and without the LM.
- Keyword spotting demo (`python -m sedalib.demo.keywords`): keywords as tags, live microphone with a waveform and a recording clock, and matches in a scrolling panel with their confidence. Two modes on seda-v0.2-tiny with 0.16 s steps: Low latency (greedy) gives a keyword's confidence as soon as the next word starts, since a word greedy search has written does not change; High accuracy (beam search + LM) gives it at the pause. A keyword shows up greyed out as soon as it is heard, and each match shows how soon after it was shown and final. Keywords and the minimum confidence can be changed while recording; a keyword counts from the moment it is added. `SEDA_MODEL`, `SEDA_CHUNK` and `SEDA_ENDPOINT_SILENCE` change the defaults.

## [1.1.0] - 2026-10-25

### Added

- Support for the new [seda-v0.2-tiny](https://huggingface.co/atasoglu/seda-v0.2-tiny) model: 4.5M parameters (seda-v0.2: 66M), distilled from seda-v0.2 for slow CPUs, phones and the browser. 10.51 WER on FLEURS-TR test in the `accurate` mode, 11.24 in `balanced` (Whisper small: 11.87). All modes work with it.
- `chunk=8` and `chunk=16`: 0.16 and 0.32 s streaming steps, for the lowest latency. seda-v0.2 and seda-v0.2-tiny ship them.
- The demo can switch between seda-v0.2 and seda-v0.2-tiny in the options panel. Options a model does not support are reported instead of applied.

### Changed

- Model tests allow one word error in the transcript (the tiny model's greedy search), and compare the other checks with the model's own transcript.

## [1.0.0] - 2026-10-18

### Added

- Support for the new [seda-v0.2](https://huggingface.co/atasoglu/seda-v0.2) model, now the default: 6.38 WER on FLEURS-TR test in the `accurate` mode, 7.26 in `balanced` (seda-v0.1: 11.60).
- `mode` presets: `fast`, `balanced` (default) and `accurate`, plus `use_lm`, `two_pass` and `chunk` to override them.
- Second pass (`two_pass`, part of `accurate`): each utterance is decoded again with 20 s of left context and beam search + LM. It runs in a background thread while the utterance is spoken, so the final text arrives about 0.4 s after the speech.
- End of speech by Silero VAD v6 (`vad`, on by default when the model ships it), after a pause of `endpoint_silence` seconds (default 0.25 s).
- `Stream.end_utterance()` returns the final text and starts the next utterance. `Stream.cut()` returns an `Utterance` whose `finalize()` can run in another thread while the stream keeps accepting audio.
- Optional formatter (`punctuate=True`, needs the `format` extra): digits, punctuation, casing and apostrophes. `sedalib.itn` converts spoken numbers to digits without the extra.
- `Stream` methods may be called from different threads.
- The demo has a control panel for all options with an Apply button that loads and warms up the models. It shows live formatted text and how long the final text took after the speech ended.
- Tests (`uv run pytest`), run in CI after lint against seda-v0.2 and seda-v0.1.

### Changed

- `use_lm=False` now uses greedy search instead of beam search without the LM, which is faster.
- `Stream.reset()` also drops audio that was accepted but not decoded yet. It used to leak into the next utterance.
- The silence appended at the end of an utterance depends on the chunk size (0.9 s for 0.64 s chunks, 1.5 s for 1.28 s chunks).

### Fixed

- Without the VAD, a long silence before any speech no longer counts as an endpoint, and it no longer splits the utterance that follows.

### Compatibility

- seda-v0.1 still works in the `balanced` mode, with or without `use_lm`. It lacks the files for `fast`, `accurate`, the VAD and the formatter.
- sedalib 0.1 and 0.2 work with seda-v0.2 as before: they load the 1.28 s streaming model at the repo root. sedalib 0.1.0 pads too little silence for 1.28 s chunks and may drop the last word, so upgrade.

## [0.2.1] - 2026-10-16

### Changed

- The default model is back to [seda-v0.1](https://huggingface.co/atasoglu/seda-v0.1), because seda-v0.2 is not public yet. 0.2.0 pointed to seda-v0.2 by default and fails to download the model; upgrade to 0.2.1.

## [0.2.0] - 2026-10-16

### Changed

- The default model was switched to seda-v0.2, which is not public yet.

### Fixed

- `Stream.finish()` (and `Recognizer.transcribe`) now appends 1.5 s of silence instead of 0.66 s, so the last word is not dropped when the audio ends right after the speech.

## [0.1.0] - 2026-10-07

### Added

- Streaming Turkish speech recognition with `Recognizer` and `Stream`, built on sherpa-onnx.
- Support for the [seda-v0.1](https://huggingface.co/atasoglu/seda-v0.1) model, downloaded and cached from the Hugging Face Hub, with an optional language model.
- `read_wav` helper for loading 16-bit PCM WAV files.
- Microphone streaming example (`examples/streaming.py`).
- Gradio demo with live microphone streaming, file transcription and performance stats, available via the `demo` extra.
