"""Replay a live_mic.py recording through whichever sedalib is first on the path (PYTHONPATH picks a
worktree), in the same 512-sample pieces, and print each endpoint with its step and whether the VAD
or the fallback fired it.

    PYTHONPATH=<worktree>/src uv run --with numpy python .claude/skills/verify/replay.py <rec.wav>
"""

import json
import sys
import wave
from bisect import bisect_right
from itertools import accumulate

import numpy as np

import sedalib
from sedalib import Recognizer

SR, CHUNK = 16000, 512


def main() -> None:
    path = sys.argv[1]
    with open(path + ".json", encoding="utf-8") as f:
        steps = json.load(f)
    starts = [0, *accumulate(s["seconds"] for s in steps)]
    with wave.open(path) as w:
        a = (
            np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
            / 32768
        )
    print("sedalib:", sedalib.__file__.split("/src/")[0])
    stream = Recognizer.from_pretrained(vad=True).stream()
    for i in range(0, len(a), CHUNK):
        t = (i + CHUNK) / SR
        stream.accept(a[i : i + CHUNK], sample_rate=SR)
        if stream.is_endpoint:
            via = "VAD" if stream._vad.ended else "yedek"
            step = steps[min(bisect_right(starts, t) - 1, len(steps) - 1)]["name"]
            print(f"  {t:6.2f} s [{step:15s}] {via:5s} {stream.end_utterance()!r}")
    print(f"  kalan (takılı) kısmi metin: {stream.text!r}")


if __name__ == "__main__":
    main()
