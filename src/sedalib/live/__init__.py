"""seda-live: one Gemma that thinks while it already speaks. Text in, text out; speech is added around it."""

import codecs
import json
import queue
import struct
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..hub import download
from .engine import Engine, EngineError, download_engine
from .text import is_small_talk, split_sentences, tidy, words

__all__ = ["DEFAULT_REPO_ID", "EngineError", "Event", "LiveModel"]

DEFAULT_REPO_ID = "atasoglu/seda-live-v1"
_GEMMA = "gemma/gemma-4-e2b-it-Q4_K_M.gguf"
_ADAPTER = "talker/talker-lora-f16.gguf"
_VISION = "gemma/mmproj-gemma-4-e2b-it-vision-Q8_0.gguf"
_IMAGE_TOKENS = 280
_IMAGE_RULE = (
    " Kullanıcı sana bir görüntü gösteriyor. Sorduğu şey görüntüde yoksa ya da okunmuyorsa"
    " bunu açıkça söyle, uydurma."
)
_FILES = ["config.json", "router/*", _GEMMA, _ADAPTER]
_END_OF_TURN = 106  # <turn|>
_OPEN, _CLOSE = "<|channel>", "<channel|>"
_STOP = ("<turn|>", "<eos>")
_USER = "<|turn>user\n"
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


def _chat(history: Sequence[tuple], image=None, marker: str = "") -> str:
    """``image`` is the one that is shown: ``marker`` goes before the words it came with."""
    return "".join(
        _turn("user", t[0], marker if image and image in t[2:] else "")
        + _turn("model", t[1])
        for t in history
    )


def _newest_image(history: Sequence[tuple], image=None):
    past = [t[2] for t in history[-_REASONER_HISTORY:] if len(t) > 2 and t[2]]
    return image or (past[-1] if past else None)


class LiveModel:
    """Talker (adapter on), Reasoner (thinking) and Chat (small talk) on one set of weights.

    ``native`` is the folder with the engine libraries. Without it they are downloaded from the Hugging Face Hub.
    ``embeddings_on_disk`` does not read a table of 1.9 GB ahead, only its rows when they are needed. This saves memory
    on Linux; on Windows only the file cache of the system gets smaller. A slow disk may slow the model down.
    """

    hub: tuple[str, str | None] | None = (
        None  # repository and revision, when it came from the Hub
    )
    marker = ""  # stands for an image in a prompt; empty until images can be read

    def __init__(
        self,
        model_dir: str | Path,
        native: str | Path | None = None,
        *,
        embeddings_on_disk: bool = False,
    ):
        self._loading = threading.Lock()
        d = self.path = Path(model_dir)
        self.config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.router = json.loads(
            (d / "router" / "router.json").read_text(encoding="utf-8")
        )
        head = _read_safetensors(d / "router" / "router.safetensors")
        self.engine = Engine(
            Path(native or download_engine()),
            d / _GEMMA,
            d / _ADAPTER,
            embeddings_on_disk,
        )
        self._plain = self.engine.group(8192, 2, kept=2)  # Reasoner, small talk
        self._talker = self.engine.group(
            2048, 1, adapter=self.config["talker"]["adapter_scale"], kept=1
        )
        self.engine.start(
            self.router["layer_input"], _END_OF_TURN, head["weight"], head["bias"]
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        native: str | Path | None = None,
        revision: str | None = None,
        embeddings_on_disk: bool = False,
    ) -> "LiveModel":
        path = download(repo_id, revision=revision, files=_FILES)
        model = cls(path, native, embeddings_on_disk=embeddings_on_disk)
        model.hub = repo_id, revision
        return model

    def load_vision(self) -> None:
        """Let the Reasoner see images. Takes about 0.4 GB more of graphics memory.

        With a model from the Hub, the first call downloads the image encoder.
        """
        with self._loading:
            if self.marker:
                return
            path = self.path / _VISION
            if not path.is_file() and self.hub:
                repo_id, revision = self.hub
                path = download(repo_id, revision=revision, files=[_VISION]) / _VISION
            if not path.is_file():
                raise FileNotFoundError(path)
            self.marker = self.engine.load_vision(path, _IMAGE_TOKENS)

    def read_image(self, image: tuple[int, bytes]) -> None:
        """Encode an image ahead of the question about it. Raises when it cannot be opened."""
        for _ in self.engine.generate(self._plain, self.marker, 0, image=image):
            pass

    # --- prompts, in two parts: up to the user's newest words, and from there on
    def _talker_prompt(self, history, text):
        c = self.config["talker"]
        return (
            _turn("system", c["system_prompt"]) + _chat(history[-1:]) + _USER,
            f"{text.strip()}<turn|>\n<|turn>knowledge\n<sil><turn|>\n<|turn>model\n",
        )

    def _reasoner_prompt(self, history, text, instructions="", image=None, now=False):
        """``image``: the one to show, with these words if ``now``, else with an earlier turn."""
        c = self.config["reasoner"]
        rule = _IMAGE_RULE if image else ""
        system = f"{c['system_prompt'].strip()}{rule}\n{instructions}"
        return (
            _turn("system", system, "<|think|>\n")
            + _chat(history[-_REASONER_HISTORY:], None if now else image, self.marker)
            + _USER
            + (self.marker if now else ""),
            f"{text.strip()}<turn|>\n<|turn>model\n{c['forced_prefix']}",
        )

    def _chat_prompt(self, history, text):
        c = self.config["small_talk"]
        return (
            _turn("system", c["system_prompt"])
            + _chat(history[-c["history_turns"] :])
            + _USER,
            f"{text.strip()}<turn|>\n<|turn>model\n",
        )

    def _text(self, group, prompt, limit, **options) -> Iterator[str]:
        head, rest = prompt
        decode = codecs.getincrementaldecoder("utf-8")("ignore").decode
        for piece in self.engine.generate(
            group, head + rest, limit, keep=len(head), **options
        ):
            t = decode(piece)
            if t and t not in _STOP:
                yield t

    # --- one turn
    def prime(
        self,
        history: Sequence[tuple] = (),
        *,
        image: tuple[int, bytes] | None = None,
        instructions: str = "",
    ) -> None:
        """Read all that comes before the user's next words, for example while they still speak them.

        ``reply`` with the same arguments then has only the words themselves left to read. It gives the same answer
        without this, later.
        """
        history, shown = list(history), _newest_image(history, image)
        reasoner = self._reasoner_prompt(history, "", instructions, shown, bool(image))
        work = [
            (self._plain, reasoner, shown),
            (self._talker, self._talker_prompt(history, ""), None),
            (self._plain, self._chat_prompt(history, ""), None),
        ]

        def read(group, prompt, image):
            for _ in self._text(group, (prompt[0], ""), 0, image=image):
                pass

        with ThreadPoolExecutor(len(work)) as pool:
            list(pool.map(read, *zip(*work)))

    def reply(
        self,
        text: str,
        history: Sequence[tuple] = (),
        *,
        image: tuple[int, bytes] | None = None,
        instructions: str = "",
        seed: int = 0,
        stop: threading.Event | None = None,
    ) -> Iterator[Event]:
        """Answer one utterance. ``history`` holds (user, assistant) pairs, or triples with the
        image shown at that turn. ``image`` is a new one, for the Reasoner only. Only the newest image is kept in
        the prompt, and with one in the conversation the router is skipped. ``instructions`` are added to the
        Reasoner's system prompt only; set ``stop`` to end early.

        The Talker and the Reasoner start together, before the router has decided: for small talk both are dropped.
        """
        began, history = time.perf_counter(), list(history)
        stop = stop or threading.Event()
        before = self.engine.steps() + self.engine.prompt_tokens()

        def now():
            return time.perf_counter() - began

        previous = history[-1][1] if history else ""
        if is_small_talk(text, previous):
            yield Event("route", "chat", now(), {"by": "rule"})
            yield from self._small_talk(history, text, now, stop)
            yield self._done(now, before, {})
            return

        shown = _newest_image(history, image)
        events: queue.Queue = queue.Queue()
        drop = threading.Event()  # small talk after all, or the caller left
        marks: dict[str, float] = {}

        def stopped():
            return drop.is_set() or stop.is_set()

        def run(work):
            try:
                work()
            except Exception as e:  # noqa: BLE001
                # reaches the caller through the queue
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
            prompt = self._reasoner_prompt(
                history, text, instructions, shown, bool(image)
            )
            self._reason(prompt, seed, shown, stopped, now, marks, events)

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
            yield self._done(now, before, marks)
        finally:
            drop.set()

    def _done(self, now, before, marks) -> Event:
        names = "steps", "shared", "prompt_read", "prompt_reused"
        after = self.engine.steps() + self.engine.prompt_tokens()
        info = {k: round(v, 3) for k, v in marks.items()}
        info |= {k: b - a for k, a, b in zip(names, before, after)}
        return Event("done", "", now(), info)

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

    def _reason(self, prompt, seed, image, stopped, now, marks, events) -> None:
        c = self.config["reasoner"]
        limit = c["max_thinking_tokens"]
        options = {
            "temperature": c["sampling"]["temperature"],
            "seed": seed,
            "stopped": stopped,
            "image": image,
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
            events.put(Event("thought", state["thought"].strip(), now(), {"end": True}))

        marks["reasoner_start"] = now()
        if image:
            events.put(Event("route", "think", now(), {"by": "image"}))
            scores = None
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
            head, rest = prompt
            rest += state["raw"] + "\n" + _CLOSE
            for t in self._text(self._plain, (head, rest), 400, **options):
                answer(t)
        if state["rest"].strip() and not stopped():
            put(state["rest"])
