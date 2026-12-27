"""seda-live: one Gemma that thinks while it already speaks. Text in, text out; speech is added around it."""

import codecs
import json
import queue
import struct
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..hub import download
from .engine import Engine, EngineError
from .text import is_small_talk, split_sentences, tidy, words

__all__ = ["DEFAULT_REPO_ID", "EngineError", "Event", "LiveModel"]

DEFAULT_REPO_ID = "atasoglu/seda-live-v1"
_GEMMA = "gemma/gemma-4-e2b-it-Q4_K_M.gguf"
_ADAPTER = "talker/talker-lora-f16.gguf"
_FILES = ["config.json", "router/*", _GEMMA, _ADAPTER]
_END_OF_TURN = 106  # <turn|>
_OPEN, _CLOSE = "<|channel>", "<channel|>"
_STOP = ("<turn|>", "<eos>")
_REASONER_HISTORY = 12


@dataclass(frozen=True)
class Event:
    """``kind``: route, talker, thought, answer or done. ``seconds``: since the call. ``info``: details of route and done."""

    kind: str
    text: str = ""
    seconds: float = 0.0
    info: dict = field(default_factory=dict)


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    out = {}
    for name, t in json.loads(raw[8 : 8 + n]).items():
        if name != "__metadata__":
            a, b = t["data_offsets"]
            out[name] = np.frombuffer(raw[8 + n + a : 8 + n + b], np.float32).reshape(
                t["shape"]
            )
    return out


def _turn(role: str, text: str, before: str = "") -> str:
    return f"<|turn>{role}\n{before}{text.strip()}<turn|>\n"


def _chat(history: Sequence[tuple[str, str]]) -> str:
    return "".join(_turn("user", u) + _turn("model", a) for u, a in history)


class LiveModel:
    """Talker (adapter on), Reasoner (thinking) and Chat (small talk) on one set of weights.

    ``native`` is the folder with the engine library and the ggml backends.
    """

    def __init__(self, model_dir: str | Path, native: str | Path):
        d = Path(model_dir)
        self.config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.router = json.loads(
            (d / "router" / "router.json").read_text(encoding="utf-8")
        )
        head = _read_safetensors(d / "router" / "router.safetensors")
        self.engine = Engine(Path(native), d / _GEMMA, d / _ADAPTER)
        self._plain = self.engine.group(8192, 2)
        self._talker = self.engine.group(
            2048, 1, adapter=self.config["talker"]["adapter_scale"]
        )
        self.engine.start(
            self.router["layer_input"], _END_OF_TURN, head["weight"], head["bias"]
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        native: str | Path,
        revision: str | None = None,
    ) -> "LiveModel":
        return cls(download(repo_id, revision=revision, files=_FILES), native)

    # --- prompts
    def _talker_prompt(self, history, text):
        c = self.config["talker"]
        return (
            _turn("system", c["system_prompt"])
            + _chat(history[-1:])
            + _turn("user", text)
            + "<|turn>knowledge\n<sil><turn|>\n<|turn>model\n"
        )

    def _reasoner_prompt(self, history, text, instructions=""):
        c = self.config["reasoner"]
        system = f"{c['system_prompt']}\n{instructions}"
        return (
            _turn("system", system, "<|think|>\n")
            + _chat(history[-_REASONER_HISTORY:])
            + _turn("user", text)
            + "<|turn>model\n"
            + c["forced_prefix"]
        )

    def _chat_prompt(self, history, text):
        c = self.config["small_talk"]
        return (
            _turn("system", c["system_prompt"])
            + _chat(history[-c["history_turns"] :])
            + _turn("user", text)
            + "<|turn>model\n"
        )

    def _text(self, *args, **options) -> Iterator[str]:
        decode = codecs.getincrementaldecoder("utf-8")("ignore").decode
        for piece in self.engine.generate(*args, **options):
            t = decode(piece)
            if t and t not in _STOP:
                yield t

    # --- one turn
    def reply(
        self,
        text: str,
        history: Sequence[tuple[str, str]] = (),
        *,
        instructions: str = "",
        seed: int = 0,
        stop: threading.Event | None = None,
    ) -> Iterator[Event]:
        """Answer one utterance. ``history`` holds (user, assistant) pairs; ``instructions`` are added to the
        Reasoner's system prompt only; set ``stop`` to end early.

        The Talker and the Reasoner start together, before the router has decided: for small talk both are dropped.
        """
        began, history = time.perf_counter(), list(history)
        stop = stop or threading.Event()
        steps = self.engine.steps()

        def now():
            return time.perf_counter() - began

        previous = history[-1][1] if history else ""
        if is_small_talk(text, previous):
            yield Event("route", "chat", now(), {"by": "rule"})
            yield from self._small_talk(history, text, now, stop)
            yield self._done(now, steps, {})
            return

        events: queue.Queue = queue.Queue()
        drop = threading.Event()  # small talk after all, or the caller left
        marks: dict[str, float] = {}

        def stopped():
            return drop.is_set() or stop.is_set()

        def run(work):
            try:
                work()
            except Exception as e:  # reaches the caller through the queue
                events.put(e)
            finally:
                events.put(None)

        def talker():
            c = self.config["talker"]
            said = ""
            marks["talker_start"] = now()
            for t in self._text(
                self._talker,
                self._talker_prompt(history, text),
                60,
                temperature=c["sampling"]["temperature"],
                stopped=stopped,
            ):
                marks.setdefault("talker_token", now())
                said += t
                whole, _ = split_sentences(said + " .")
                if whole and said.rstrip()[-1:] in ".!?…":
                    said = whole[0]
                    break
            if said.strip() and not stopped():
                events.put(Event("talker", tidy(said), now()))

        def reasoner():
            prompt = self._reasoner_prompt(history, text, instructions)
            self._reason(prompt, seed, stopped, now, marks, events)

        threads = [
            threading.Thread(target=run, args=(w,), daemon=True)
            for w in (talker, reasoner)
        ]
        for t in threads:
            t.start()

        held: list[Event] = []
        routed, running, first = False, 2, ""
        try:
            while running:
                e = events.get()
                if e is None:
                    running -= 1
                    continue
                if isinstance(e, Exception):
                    raise e
                if e.kind == "route":
                    yield e
                    if e.text == "chat":
                        drop.set()
                        for t in threads:
                            t.join()
                        yield from self._small_talk(history, text, now, stop)
                        break
                    routed = True
                    ready, held = held, []
                elif not routed:
                    held.append(e)
                    continue
                else:
                    ready = [e]
                for x in ready:
                    if x.kind == "talker":
                        first = x.text
                    w = words(x.text)
                    if x.kind == "answer" and w and words(first)[: len(w)] == w:
                        continue  # the Talker has already said it
                    yield x
            yield self._done(now, steps, marks)
        finally:
            drop.set()

    def _done(self, now, steps, marks) -> Event:
        a, b = self.engine.steps()
        info = {k: round(v, 3) for k, v in marks.items()}
        return Event(
            "done", "", now(), {**info, "steps": a - steps[0], "shared": b - steps[1]}
        )

    def _small_talk(self, history, text, now, stop) -> Iterator[Event]:
        c, rest = self.config["small_talk"], ""
        for t in self._text(
            self._plain,
            self._chat_prompt(history, text),
            c["max_tokens"],
            temperature=c["sampling"]["temperature"],
            stopped=stop.is_set,
        ):
            whole, rest = split_sentences(rest + t)
            for s in whole:
                yield Event("answer", tidy(s), now(), {"by": "chat"})
        if rest.strip():
            yield Event("answer", tidy(rest), now(), {"by": "chat"})

    def _reason(self, prompt, seed, stopped, now, marks, events) -> None:
        c = self.config["reasoner"]
        limit = c["max_thinking_tokens"]
        options = {
            "temperature": c["sampling"]["temperature"],
            "seed": seed,
            "stopped": stopped,
        }
        state = {"open": True, "raw": "", "thought": "", "n": 0, "rest": ""}

        def scores(p):
            chat = p[0] >= self.router["thresholds"]["chat"]
            info = {"by": "router", "scores": dict(zip(self.router["labels"], p))}
            events.put(Event("route", "chat" if chat else "think", now(), info))

        def answer(t):
            whole, state["rest"] = split_sentences(state["rest"] + t)
            for s in whole:
                put(s)

        def put(s):
            s = tidy(s)
            if words(s):
                marks.setdefault("answer", now())
                events.put(Event("answer", s, now(), {"by": "reasoner"}))

        def close():
            state["open"] = False
            marks["thought"] = now()
            events.put(
                Event("thought", state["thought"].strip(), now(), {"end": True})
            )

        marks["reasoner_start"] = now()
        for t in self._text(
            self._plain, prompt, limit + 400, on_scores=scores, **options
        ):
            marks.setdefault("reasoner_token", now())
            state["raw"] += t
            if t == _CLOSE:
                close()
            elif t == _OPEN:
                state["open"] = True
            elif state["open"]:
                state["thought"] += t
                state["n"] += 1
                if state["n"] % 16 == 0:
                    events.put(Event("thought", state["thought"].strip(), now()))
                if state["n"] >= limit:
                    break
            else:
                answer(t)
        marks["thinking_tokens"] = state["n"]
        if state["open"] and state["n"] >= limit and not stopped():
            close()  # answer from what there is
            for t in self._text(
                self._plain, prompt + state["raw"] + "\n" + _CLOSE, 400, **options
            ):
                answer(t)
        if state["rest"].strip() and not stopped():
            put(state["rest"])
