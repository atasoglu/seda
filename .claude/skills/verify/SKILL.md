---
name: verify
description: Verify a sedalib change at its public API, before/after, with file audio instead of a microphone.
---

sedalib is a library: the surface is `from sedalib import Recognizer, KeywordSpotter, Synthesizer`, not `src/` internals.

- Models download from the Hub on first use (`Recognizer.from_pretrained()`); numpy is not a dependency: `uv run --with numpy python script.py`.
- No microphone: feed `tests/data/speech.wav` (FLEURS, "bazı festivaller küçük çocuklu aileler ...") in 512-sample pieces, like `examples/streaming.py` does with a mic, and check `accept()`, `is_endpoint`, `end_utterance()`.
- Short words that stress the VAD: "küçük" = samples 1.86-2.36 s, "kamp" = 4.06-4.48 s; pad 0.3 s before and 3 s of zeros after.
- Before/after: `git worktree add --detach <scratch>/old HEAD`, then `PYTHONPATH=<scratch>/old/src uv run --with numpy python script.py` runs the old code (check the printed `sedalib.__file__`). Remove the worktree after. Do not `git stash` the change to measure the old code.
- Pass a non-16 kHz rate (44100) to exercise the resamplers.

## Live microphone (when the change touches streaming, the VAD or endpoints)

File audio cut from `speech.wav` is not enough: a real voice, room and microphone hit cases it misses (issue #2 showed up live on "hayır" and a whisper, not only on cut words). Do both.

1. Check a microphone exists: `uv run --group examples python -c "import sounddevice as sd; print(sd.query_devices())"`.
2. Ask the user to run the guided session with `!`, so the prompts show up live in their terminal (Claude cannot hear or time their speech):
   `! cd <repo> && uv run --group examples --with numpy python .claude/skills/verify/live_mic.py basic <scratchpad>/live_basic.wav`
   Then `hard` (very short sounds, distance, background noise; tell them to have music or a video ready for step 8). Each step prints partials and `ENDPOINT (VAD|yedek)` with its time; the WAV and a `.json` of the steps are saved.
3. Replay the same recording through the old and the new code, which makes the live run a before/after:
   `git worktree add --detach <scratchpad>/old HEAD`, then for each `P` in `<scratchpad>/old/src` and empty: `PYTHONPATH=$P uv run --with numpy python .claude/skills/verify/replay.py <scratchpad>/live_basic.wav`. A variant under test: copy `src/` into the scratchpad, patch it, and replay with that `PYTHONPATH`.
4. Compare per step: endpoint or stuck (`kalan` partial), which path fired it, the text, the time. Read empty endpoints (`''`) as non-word sounds the VAD heard.

Gotchas: the output of a `!` command may not reach Claude; ask the user to paste it if it doesn't. Replay of noisy speech can differ slightly from the live run (the WAV is 16-bit). `ENDPOINT (yedek)` reads `stream._vad`, so it needs `vad=True`.
