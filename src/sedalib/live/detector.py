"""From microphone frames to turns: when speech starts, pauses and ends, and when it interrupts the assistant."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

FRAME = 512  # samples at 16 kHz
FRAME_MS = 32
_START, _STAY, _STRONG = 0.5, 0.35, 0.8
_PRE_ROLL, _CHUNK, _LONGEST = 14, 8, 875  # frames
_SHORT_MS, _MIN_MS, _SURE = 1200, 200, 0.5


class SpeechProbability:
    """Silero VAD, one probability for each frame."""

    def __init__(self, model: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._tail = np.zeros(64, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._tail, frame])[None]
        self._tail = frame[-64:]
        feeds = {"input": x, "state": self._state, "sr": np.array(16000, np.int64)}
        out, self._state = self._session.run(None, feeds)
        return float(out[0, 0])


class TurnDetector:
    """``on(name, **details)`` is called with start, duck, brief, speech, prepare, resume, end and discard.

    A pause of ``prepare`` ms announces that the turn may be over, so that the answer can be prepared;
    ``silence`` ms ends it. While the assistant is busy, ``interrupt`` ms of clear speech cut it off.
    """

    def __init__(
        self,
        on: Callable,
        *,
        silence: int = 500,
        interrupt: int = 300,
        prepare: int = 192,
    ):
        self.on, self.silence, self.interrupt = on, silence, interrupt
        self.prepare_after = prepare
        self.reset()

    def reset(self) -> None:
        self.speaking = self.preparing = self.ducked = self.asked = False
        self._pre, self._voiced, self._strong, self.frames = [], [], [], []
        self._sent = self._quiet = self._count = self._since = 0
        self._score = 0.0

    def forget_brief(self) -> None:
        """After a "dur": forget it, but keep what came since, which may be the start of a question."""
        n = self._since if self.asked else 0
        kept = [x[-n:] if n else [] for x in (self._pre, self._voiced, self._strong)]
        self.reset()
        self._pre, self._voiced, self._strong = kept

    def push(self, frame: np.ndarray, at: float, p: float, busy: bool) -> None:
        voice = p > (_STAY if self.speaking else _START)
        if not self.speaking:
            self._wait(frame, at, p, voice, busy)
            return
        self.frames.append(frame)
        if len(self.frames) - self._sent >= _CHUNK:
            self.on("speech", frames=self.frames[self._sent :], voiced=voice)
            self._sent = len(self.frames)
        if voice:
            self._count += 1
            self._score += p
            self._quiet, self._last = 0, at
            if self.preparing:
                self.preparing = False
                self.on("resume")
        else:
            self._quiet += FRAME_MS
        ms = self._count * FRAME_MS
        if (
            not self.preparing
            and self._quiet == self.prepare_after < self.silence
            and ms >= _MIN_MS
        ):
            self.preparing = True
            self.on("prepare", **self._info())
        if self._quiet < self.silence and len(self.frames) <= _LONGEST:
            return
        info, prepared = self._info(), self.preparing
        self.reset()
        if ms < _MIN_MS or (ms <= _SHORT_MS and info["score"] < _SURE):
            self.on("discard")
        else:
            self.on("end", prepared=prepared, **info)

    def _info(self) -> dict:
        return {
            "rest": self.frames[self._sent :],
            "score": self._score / max(1, self._count),
            "last_voiced": self._last,
        }

    def _wait(self, frame, at, p, voice, busy) -> None:
        need = -(-self.interrupt // FRAME_MS)
        self._since += 1
        self._pre = [*self._pre, frame][-(_PRE_ROLL + self.interrupt // FRAME_MS) :]
        self._voiced = [*self._voiced, at if voice else 0][-(need + 4) :]
        self._strong = [*self._strong, p > _STRONG][-(need + 4) :]
        n = sum(map(bool, self._voiced))
        if busy and n >= 3 and not self.ducked:
            self.ducked = True  # turn the voice down at once, stop it if speech goes on
            self.on("duck", on=True)
        if self.ducked and busy and not self.asked and not any(self._voiced[-3:]):
            self.asked, self._since = True, 0
            self.on("brief", frames=list(self._pre))
        if self.ducked and not n:
            self.ducked = self.asked = False
            self.on("duck", on=False)
        if not voice or (sum(self._strong) < need if busy else n < 3):
            return
        first = next(x for x in self._voiced if x)
        frames = self._pre
        self.reset()
        self.speaking, self.frames = True, frames
        self._count, self._score, self._last = n, n * p, at
        self.on("start", interrupting=busy, first=first)
