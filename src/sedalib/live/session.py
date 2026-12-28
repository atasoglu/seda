"""One conversation by voice: microphone frames in, events and sound out."""

import json
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..hub import download
from . import _FILES, DEFAULT_REPO_ID, LiveModel
from .audio import SpeechRecognizer, Voice, WrittenForm
from .detector import FRAME, SpeechProbability, TurnDetector
from .engine import EngineError, download_engine
from .text import (
    is_not_speech,
    is_stop,
    is_stop_remainder,
    is_unclear_interruption,
)

_CONTINUE = 2.0  # seconds: cut off sooner than this, the user had only paused
_REPORT = 0.3  # seconds to wait for the player's report after an interruption
_STALL = 2.0  # seconds of silence after the Talker's sentence, then one of these, once in a turn
_STALLS = [
    "Biraz daha düşünüyorum.",
    "Bir saniye daha lütfen.",
    "Neredeyse hazır.",
    "Üzerinde çalışıyorum.",
    "Hemen toparlıyorum.",
    "Az kaldı.",
    "Kontrol etmeye devam ediyorum.",
    "Son bir kez bakıyorum.",
    "Hemen dönüyorum size.",
    "Birazdan söylüyorum.",
    "Biraz daha zaman istiyorum.",
    "Tamamlamak üzereyim.",
]
_SOURCES = {"talker": "talker", "reasoner": "reasoner", "chat": "small_talk"}


class LiveAssistant:
    """The models, loaded once and shared by all sessions."""

    def __init__(
        self,
        model_dir: str | Path,
        native: str | Path | None = None,
        *,
        embeddings_on_disk: bool = False,
    ):
        d, native = Path(model_dir), Path(native or download_engine())
        self.model = LiveModel(d, native, embeddings_on_disk=embeddings_on_disk)
        c = self.config = self.model.config
        self.recognizer = SpeechRecognizer(
            native, d / c["asr"]["model"], d / c["asr"]["language_model"]
        )
        self.written = WrittenForm(
            native, d / c["formatter"]["model"], d / c["formatter"]["tokenizer"]
        )
        vocab = json.loads((d / c["tts"]["vocab"]).read_text(encoding="utf-8"))["vocab"]
        self.voice = Voice(native, d / c["tts"]["model"], vocab)
        self.vad = d / c["vad"]["model"]
        # The first use of every part is slow; the first user should not pay for it
        self.written("bugün ankarada hava yirmi dört derece")
        self.recognizer.stream().finish()
        for text in ("Merhaba.", "Türkiye'nin başkenti neresi?"):
            for _ in self.model.reply(text):
                pass
        for _ in self.voice.stream("Merhaba, nasılsınız?"):
            pass

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        native: str | Path | None = None,
        revision: str | None = None,
        embeddings_on_disk: bool = False,
    ) -> "LiveAssistant":
        files = [*_FILES, "asr/*", "formatter/*", "tts/*", "vad/*"]
        path = download(repo_id, revision=revision, files=files)
        assistant = cls(path, native, embeddings_on_disk=embeddings_on_disk)
        assistant.model.hub = repo_id, revision
        return assistant


class LiveSession:
    """``emit(type, **details)`` is called from several threads.

    listening, duck { on }, partial { text }, user { turn, text, image }, say { turn, part, text, kind, source, times },
    audio { turn, part, samples } (48 kHz float32), whole { turn, part } (all of its sound has been sent),
    thought { turn, text, end }, done { turn, times },
    interrupted { turn }, stopped { turn }, not_speech, discarded, error { message }.
    """

    def __init__(self, assistant: LiveAssistant, emit: Callable[..., None]):
        self.a, self.emit = assistant, emit
        vad = assistant.config["vad"]
        self.detector = TurnDetector(
            self._on,
            silence=vad["end_of_turn_silence_ms"],
            prepare=vad["prepare_after_silence_ms"],
        )
        self._probability = SpeechProbability(assistant.vad)
        self._ears = ThreadPoolExecutor(1)  # one after the other, in order
        self._control = ThreadPoolExecutor(1)
        self._reader = ThreadPoolExecutor(1)
        self._stream = assistant.recognizer.stream()
        self._left = np.zeros(0, np.float32)
        self._peeking = self._interrupting = False
        self._utterance = 0
        self.history: list[tuple] = []
        self.pending = ""
        self.turn: Turn | None = None
        self.candidate: Turn | None = None
        self._confirming: Turn | None = None
        self._number = self._stalls = self._images = 0
        self.image: tuple[int, bytes] | None = None
        self.spoken = True  # False: text only, no sound is made
        self.instructions = ""  # added to the Reasoner's system prompt

    # --- what the user does
    def push(self, samples: np.ndarray) -> None:
        """Microphone audio, 16 kHz float32 mono, in pieces of any length and in real time."""
        x, at = np.concatenate([self._left, samples]), time.perf_counter()
        for i in range(0, len(x) - FRAME + 1, FRAME):
            frame = x[i : i + FRAME].astype(np.float32)
            self.detector.push(frame, at, self._probability(frame), self.busy)
        self._left = x[len(x) // FRAME * FRAME :]

    def ask(self, text: str = "", samples: np.ndarray | None = None) -> None:
        """Answer a written question or a finished recording (16 kHz) at once, without the detector."""
        self._drop()
        if self.turn:
            self.turn.cancel()
        turn = Turn(self, self._number + 1, [], 1.0, given=(text, samples))
        self._confirming = turn
        turn.start()
        self._work(self._control, self._confirm, turn)

    def heard(self, turn: int, parts: dict[int, float] | float) -> None:
        """The player reports the seconds it has played: of each part, or of the whole turn in one go."""
        t = self.turn
        if t and t.number == turn:
            if not isinstance(parts, dict):
                left, parts = parts, {}
                for p in t.parts:
                    parts[p["number"]] = left
                    left -= p["samples"] / Voice.SAMPLE_RATE
            t.played = parts
            t.reported.set()
            t.sound_until = min(t.sound_until, time.perf_counter())  # it has stopped

    def attach(self, image: bytes | None) -> None:
        """Show a JPEG or PNG with the next question; ``None`` takes it back. Returns when it has been read."""
        self.image = None
        if image:
            self._images += 1
            new = (id(self) % 2**31 * 2**20 + self._images, image)
            self.a.model.read_image(new)
            self.image = new

    def mute(self) -> None:
        self._drop()
        self.detector.reset()
        self._probability.reset()
        self._left = np.zeros(0, np.float32)

    def stop(self) -> None:
        """Be quiet: no answer, and the question is not joined to the next words."""
        self._drop()
        if self.busy:
            self._quiet()

    def pause(self) -> None:
        """Silent and deaf; the conversation stays. Also takes back a question that was just asked."""
        if self._confirming is not self.turn and self._confirming:
            self._confirming.cancel()
        self.stop()
        self.mute()

    def new_chat(self) -> None:
        self._drop()
        if self.turn:
            self.turn.cancel()
        self.history, self.pending, self.turn, self.image = [], "", None, None
        self.detector.reset()

    def close(self) -> None:
        self.new_chat()
        self._ears.shutdown(wait=False, cancel_futures=True)
        self._control.shutdown(wait=False, cancel_futures=True)
        self._reader.shutdown(wait=False, cancel_futures=True)

    @property
    def busy(self) -> bool:
        t = self.turn
        return bool(t and not t.cancelled and (not t.finished or t.playing))

    def _work(self, pool: ThreadPoolExecutor, work: Callable, *args) -> None:
        """Run in the background; a failure is reported instead of lost."""

        def run():
            try:
                work(*args)
            except Exception as e:  # noqa: BLE001
                self.emit("error", message=f"{type(e).__name__}: {e}")

        pool.submit(run)

    # --- what the detector reports
    def _on(self, name: str, **d) -> None:
        getattr(self, f"_on_{name}")(**d)

    def _on_duck(self, on):
        self.emit("duck", on=on)

    def _on_start(self, interrupting, first):
        self._utterance += 1
        self._interrupting = interrupting

        def fresh():
            self._stream = self.a.recognizer.stream()

        self._work(self._ears, fresh)
        if interrupting and self.turn:
            self.turn.cancel()
            self.emit("interrupted", turn=self.turn.number)
        self.emit("listening")
        self._work(self._reader, self._prime)

    def _prime(self) -> None:
        """While the user speaks, the model reads the conversation up to their words."""
        history, _, image = self.context()
        try:
            self.a.model.prime(
                history, image=self.image or image, instructions=self.instructions
            )
        except EngineError:
            pass  # the answer meets the same problem and reports it

    def _on_speech(self, frames, voiced):
        self._work(self._ears, lambda: self._stream.feed(np.concatenate(frames)))
        if voiced and not self._peeking:  # words for the screen
            self._peeking, utterance = True, self._utterance

            def peek():
                try:
                    text = self._stream.copy().finish()
                    if text and utterance == self._utterance and self.detector.speaking:
                        self.emit("partial", text=text)
                finally:
                    self._peeking = False

            self._work(self._ears, peek)

    def _on_brief(self, frames):
        turn = self.turn

        def listen():
            s = self.a.recognizer.stream()
            s.feed(np.concatenate(frames))
            text = s.finish()
            if (
                (is_stop(text) or is_unclear_interruption(text))
                and turn
                and turn is self.turn
                and not turn.cancelled
            ):
                self._quiet()

        self._work(self._ears, listen)

    def _on_prepare(self, rest, score, last_voiced):
        self._drop()
        if self.turn:
            self.turn.cancel()
        self.candidate = Turn(self, self._number + 1, rest, score)
        self.candidate.start()

    def _on_resume(self):
        self._drop()

    def _on_discard(self):
        self._drop()
        self.emit("discarded")

    def _on_end(self, prepared, rest, score, last_voiced):
        if not prepared or not self.candidate:
            self._on_prepare(rest, score, last_voiced)
        turn, self.candidate = self.candidate, None
        turn.last_voiced, turn.confirmed_at = last_voiced, time.perf_counter()
        self._confirming = turn
        self._work(self._control, self._confirm, turn)

    def _confirm(self, turn: "Turn") -> None:
        turn.heard.wait(2)
        if turn.cancelled:
            return
        if turn.given:
            silent = not turn.raw
        else:
            silent = is_not_speech(turn.raw, turn.score)
        if silent:
            turn.cancel()
            self.emit("not_speech")
            return
        old = self.turn
        recent = (
            not turn.given
            and old
            and (
                self._interrupting
                or old.stopped
                or time.perf_counter() - old.sound_until < 2
            )
        )
        if recent and (
            is_stop(turn.raw)
            or (
                self._interrupting
                and (is_stop_remainder(turn.raw) or is_unclear_interruption(turn.raw))
            )
        ):
            turn.cancel()
            self._quiet()
            return
        self.history, self.pending = turn.history, turn.pending
        self._number, self.turn = turn.number, turn
        shown = turn.image is not None and turn.image is self.image
        if shown:
            self.image = None
        self.emit("user", turn=turn.number, text=turn.own, image=shown)
        turn.release()

    def _drop(self) -> None:
        if self.candidate:
            self.candidate.cancel()
        self.candidate = None

    def _quiet(self) -> None:
        self._drop()
        turn = self.turn
        turn.stopped = True
        turn.cancel()
        if not self.detector.speaking:
            self.detector.forget_brief()
        self.emit("stopped", turn=turn.number)

    def context(self) -> tuple[list[tuple], str, tuple[int, bytes] | None]:
        """History, unfinished question and its image, as the next turn sees them."""
        t = self.turn
        if not t:
            return self.history, self.pending, None
        t.heard.wait(2)
        said = t.heard_answer()
        question = " ".join(x for x in (self.pending, t.raw) if x)
        if (
            not said
            and not t.stopped
            and not t.given  # sent as a whole question, so it is not half a sentence
            and t.cut_after is not None
            and t.cut_after < _CONTINUE
        ):
            return (
                self.history,
                question,
                t.image,
            )  # the next words continue the sentence
        turn = (t.text or question or "(anlaşılamadı)", said or "…", t.image)
        return [*self.history, turn], "", None


class Turn:
    """Prepared while the user may still go on; nothing is heard before ``release``."""

    def __init__(self, session, number: int, rest, score: float, given=None):
        self.given = given  # (text, samples) instead of the microphone
        self.image: tuple[int, bytes] | None = None
        self.played: dict[int, float] | None = None
        self.reported = threading.Event()
        self.s, self.number, self.rest, self.score = session, number, rest, score
        self.raw = self.own = self.text = self.pending = ""
        self.history: list = []
        self.heard, self.confirmed = threading.Event(), threading.Event()
        self._cancel = threading.Event()
        self._lines: queue.Queue = queue.Queue()
        self._held: list | None = []
        self._lock = threading.Lock()
        self.parts: list[dict] = []
        self.started = time.perf_counter()
        self.sound_until = 0.0
        self.finished = self.stopped = False
        self.cut_after = self.cut_at = None
        self.last_voiced = self.confirmed_at = self.started
        self.marks: dict[str, float] = {}
        self.info: dict = {}

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def playing(self) -> bool:
        return not self.cancelled and time.perf_counter() < self.sound_until

    def start(self) -> None:
        for work in (self._answer, self._speak):
            threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work) -> None:
        try:
            work()
        except Exception as e:  # noqa: BLE001
            if not self.cancelled:
                self.cancel()
                self.s.emit("error", message=f"{type(e).__name__}: {e}")

    def cancel(self) -> None:
        now = time.perf_counter()
        if not self.cancelled:
            over = self.finished and now >= self.sound_until
            self.cut_after, self.cut_at = (None if over else now - self.started), now
        self._cancel.set()
        self._lines.put(None)

    def _mark(self, name: str) -> None:
        self.marks.setdefault(name, time.perf_counter())

    def _listen(self) -> bool:
        def finish():
            if self.given:
                text, samples = self.given
                if samples is None:
                    return text
                stream = self.s.a.recognizer.stream()
                stream.feed(samples)
                return stream.finish()
            stream = self.s._stream.copy()
            if self.rest:
                stream.feed(np.concatenate(self.rest))
            return stream.finish()

        try:
            self.raw = self.s._ears.submit(finish).result()
            typed = self.given and self.given[1] is None
            self.own = (
                self.s.a.written(self.raw) if self.raw and not typed else self.raw
            )
            self.history, self.pending, image = self.s.context()
            self.image = self.s.image or image
            joined = f"{self.pending} {self.raw}" if self.pending else ""
            self.text = self.s.a.written(joined) if joined and self.raw else self.own
            self._mark("text")
        finally:
            self.heard.set()
        return bool(self.text) and not self.cancelled

    def _answer(self) -> None:
        if self._listen():
            for e in self.s.a.model.reply(
                self.text,
                self.history,
                image=self.image,
                instructions=self.s.instructions,
                seed=self.number,
                stop=self._cancel,
            ):
                if e.kind == "route":
                    self._mark("route")
                    self.info["route"] = e.text
                elif e.kind == "talker":
                    self._mark("talker")
                    self._lines.put((e.text, "filler", "talker"))
                elif e.kind == "answer":
                    self._mark("answer")
                    self._lines.put((e.text, "answer", _SOURCES[e.info["by"]]))
                elif e.kind == "thought":
                    self._mark("thinking")
                    end = e.info.get("end", False)
                    if end:
                        self._mark("thought")
                    self._show("thought", text=e.text, end=end)
                elif e.kind == "done":
                    self.info["tokens"] = e.info.get("thinking_tokens")
                    self.info["shared"] = e.info["shared"]
        self._lines.put(None)

    def _next_line(self):
        """The next sentence, or a waiting one when the answer takes long after the Talker's."""
        while True:
            try:
                return self._lines.get(timeout=0.05)
            except queue.Empty:
                waited = time.perf_counter() - self.sound_until
                if (
                    self.s.spoken
                    and self.confirmed.is_set()
                    and [p["source"] for p in self.parts] == ["talker"]
                    and waited >= _STALL
                    and not self.cancelled
                ):
                    self.s._stalls += 1
                    text = _STALLS[(self.s._stalls - 1) % len(_STALLS)]
                    return text, "filler", "stall"

    def _speak(self) -> None:
        while (line := self._next_line()) and not self.cancelled:
            text, kind, source = line
            part = {
                "number": len(self.parts),
                "text": text,
                "kind": kind,
                "source": source,
                "samples": 0,
                "whole": False,
                "ends": [],
            }
            self.parts.append(part)
            if not self.s.spoken:
                part["whole"] = True
                self._show("written", part=part)
                continue
            for x in self.s.a.voice.stream(
                text, stopped=self._cancel.is_set, word_ends=part["ends"]
            ):
                self._mark("audio")
                part["samples"] += len(x)
                self._show("audio", part=part, samples=x)
            part["whole"] = True
            self._show("whole", part=part["number"])
        if not self.cancelled:
            self.confirmed.wait()
            self.finished = True
            if not self.cancelled:
                self.s.emit("done", turn=self.number, times=self.times())

    def _show(self, name: str, **d) -> None:
        with self._lock:
            if self._held is not None:
                self._held.append((name, d))
                return
            self._send(name, **d)

    def release(self) -> None:
        with self._lock:
            held, self._held = self._held, None
            for name, d in held:
                self._send(name, **d)
        self.confirmed.set()

    def _send(self, name: str, **d) -> None:
        if self.cancelled:
            return
        if name == "written":
            shown = {k: d["part"][k] for k in ("text", "kind", "source")}
            number = d["part"]["number"]
            self.s.emit(
                "say", turn=self.number, part=number, times=self.times(), **shown
            )
            return
        if name != "audio":
            self.s.emit(name, turn=self.number, **d)
            return
        part, now = d["part"], time.perf_counter()
        begin = max(now, self.sound_until)
        self.sound_until = begin + len(d["samples"]) / Voice.SAMPLE_RATE
        if "start" not in part:
            part["start"] = begin
            self.marks.setdefault("sound", begin)
            if part["kind"] == "answer":
                self.marks.setdefault("answerSound", begin)
            shown = {k: part[k] for k in ("text", "kind", "source")}
            self.s.emit(
                "say",
                turn=self.number,
                part=part["number"],
                times=self.times(),
                **shown,
            )
        self.s.emit(
            "audio", turn=self.number, part=part["number"], samples=d["samples"]
        )

    def heard_answer(self) -> str:
        """The words of the answer that were played, by the player's report or else by the server's clock."""
        if not self.s.spoken:
            return " ".join(p["text"] for p in self.parts if p["kind"] == "answer")
        if self.cut_at and self.cut_at < self.sound_until and not self.played:
            self.reported.wait(max(0.0, self.cut_at + _REPORT - time.perf_counter()))
        out, now = [], self.cut_at or time.perf_counter()
        for p in self.parts:
            if p["kind"] != "answer" or not p["samples"] or "start" not in p:
                continue
            played = now - p["start"]
            if self.played is not None:
                played = self.played.get(p["number"], 0.0)
            words = p["text"].split()
            n = self.s.a.voice.words_heard(p["text"], p["ends"], played)
            if n:
                out.append(" ".join(words[:n]) + ("…" if n < len(words) else ""))
            if n < len(words):
                break
        return " ".join(out)

    def times(self) -> dict:
        """Milliseconds since the last voiced frame."""
        ms = {k: round(1000 * (v - self.last_voiced)) for k, v in self.marks.items()}
        ms["confirmed"] = round(1000 * (self.confirmed_at - self.last_voiced))
        tokens = self.info.get("tokens")
        if tokens and "thought" in self.marks and "thinking" in self.marks:
            seconds = self.marks["thought"] - self.marks["thinking"]
            ms["speed"] = round(max(tokens - 16, 0) / max(seconds, 0.001), 1)
        return {**ms, **self.info}
