"""Speech engines of the live model on ggml, on the CPU: recognition, written form and voice."""

import ctypes as C
import re
import threading
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ..formatter import _MAX_TOKENS, Formatter
from .engine import EngineError, load_library

_P, _S, _I = C.c_void_p, C.c_char_p, C.c_int


def _bind(library, functions):
    for name, (result, arguments) in functions.items():
        f = getattr(library, name)
        f.restype, f.argtypes = result, arguments
    return library


class SpeechRecognizer:
    """seda-v0.2: 1.28 s chunks, beam 4 with a language model."""

    def __init__(self, native: Path, model: Path, lm: Path, threads: int = 2):
        self._lib = _bind(
            load_library(native, "seda"),
            {
                "seda_yukle": (_P, [_S, _I]),
                "seda_dil": (_P, [_S]),
                "seda_soz": (_S, [_P, _I]),
                "seda_ac": (_P, [_P, _I, _I, _P]),
                "seda_kopya": (_P, [_P]),
                "seda_birak": (None, [_P]),
                "seda_ver": (_I, [_P, _P, _I, _I]),
                "seda_al": (None, [_P, _P]),
            },
        )
        self._model = self._lib.seda_yukle(str(model).encode(), threads)
        self._lm = self._lib.seda_dil(str(lm).encode())
        if not (self._model and self._lm):
            raise EngineError("could not load the recognizer")
        self._tokens = [
            self._lib.seda_soz(self._model, i).decode() for i in range(500)
        ]

    def stream(self) -> "SpeechStream":
        return SpeechStream(self, self._lib.seda_ac(self._model, 0, 4, self._lm))


class SpeechStream:
    """Not thread-safe. ``copy`` lets an ending be tried while the original goes on."""

    def __init__(self, recognizer: SpeechRecognizer, handle):
        self._r, self._h = recognizer, handle

    def copy(self) -> "SpeechStream":
        return SpeechStream(self._r, self._r._lib.seda_kopya(self._h))

    def feed(self, samples: np.ndarray, last: bool = False) -> str:
        x, lib = np.ascontiguousarray(samples, np.float32), self._r._lib
        n = lib.seda_ver(self._h, x.ctypes.data, len(x), int(last))
        if n < 0:
            raise EngineError("the recognizer failed")
        ids = np.empty(n, np.int32)
        lib.seda_al(self._h, ids.ctypes.data)
        return "".join(self._r._tokens[i] for i in ids).replace("▁", " ").strip()

    def finish(self) -> str:
        return self.feed(np.zeros(24000, np.float32), last=True)

    def __del__(self):
        self._r._lib.seda_birak(self._h)


class WrittenForm(Formatter):
    """The formatter of :mod:`sedalib.formatter` with its network on ggml."""

    def __init__(self, native: Path, model: Path, tokenizer: Path, threads: int = 2):
        from tokenizers import Tokenizer

        self._np = np
        self._tokenizer = Tokenizer.from_file(str(tokenizer))
        self._tokenizer.enable_truncation(_MAX_TOKENS)
        self._tokenizer.no_padding()
        self._lib = _bind(
            load_library(native, "bicim"),
            {"bicim_yukle": (_P, [_S, _I]), "bicim_kos": (_I, [_P, _P, _I, _P])},
        )
        self._model = self._lib.bicim_yukle(str(model).encode(), threads)
        if not self._model:
            raise EngineError("could not load the formatter")
        self._session, self._lock = self, threading.Lock()

    def run(self, _, feeds):
        ids = np.ascontiguousarray(feeds["input_ids"][0], np.int32)
        out = np.empty((len(ids), 18), np.float32)
        with self._lock:
            if self._lib.bicim_kos(
                self._model, ids.ctypes.data, len(ids), out.ctypes.data
            ):
                raise EngineError("the formatter failed")
        return out[None, :, :7], out[None, :, 7:10], out[None, :, 10:]


# --- Text for the voice. Alphabet, blocks and pieces follow frontend.py and chunker.py of EMA Lightning
# (Apache-2.0, https://huggingface.co/canberkkkkkk/ema-lightning).
_COUNTED = {
    "2": "ikili",
    "3": "üçlü",
    "4": "dörtlü",
    "5": "beşli",
    "6": "altılı",
    "8": "sekizli",
    "10": "onlu",
}
_HOUR = r"([01]?\d|2[0-4])"
_FIXES = [
    (re.compile(r"(\d+)\s?(?:[ıiuü]?nc[ıiuü])\b"), r"\1."),
    (re.compile(rf"(?<![\d.,]){_HOUR}\.([0-5]\d)(?=['’][dt])"), r"\1:\2"),
    (
        re.compile(rf"(\b[Ss]aat(?:ler)?(?:i)?\s){_HOUR}\.([0-5]\d)(?![\d.,]\d)"),
        r"\1\2:\3",
    ),
    (
        re.compile(rf"(\b[Ss]aat\s\d{{1,2}}:\d\d\s(?:ile|ve|-)\s){_HOUR}\.([0-5]\d)"),
        r"\1\2:\3",
    ),
    (re.compile(r"\b(\d+)['’]l[iıuü]\b"), lambda m: _COUNTED.get(m[1], m[0])),
    (re.compile(r"(\d:\d\d)['’][dt][ıiuü]r\b"), r"\1"),
    (re.compile(r"(?<![\d.,:])(\d+)\.(\d{1,2})(?![\d.,]*\d)"), r"\1,\2"),
]
_TYPOGRAPHY = str.maketrans(
    {
        **dict.fromkeys("’‘ʼ´`", "'"),
        **dict.fromkeys("“”„«»", '"'),
        **dict.fromkeys("–—−", "-"),
        "…": "...",
        "İ": "i",
        "I": "ı",
    }
)
_UNSAFE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)
_CUTS = (
    (re.compile(r"[.!?]+[\"')]*(?= )"), 0.25),
    (re.compile(r"[,;:](?= )"), 0.12),
    (re.compile(r"\S(?= )"), 0.12),
)
_LONGEST = 180  # letters, about ten seconds of speech


def fix_numbers(text: str) -> str:
    """Spellings that the normalizer would misread; the value of a number never changes."""
    for pattern, to in _FIXES:
        text = pattern.sub(to, text)
    return text


def _middle(words: list[str]) -> int:
    """Where to halve a long text: after the sentence end nearest the middle, else at the middle."""
    middle = len(words) // 2
    for offset in range(max(1, len(words) // 4) + 1):
        for i in (middle - offset, middle + offset):
            if 0 < i < len(words) and words[i - 1].endswith((".", "!", "?", ";")):
                return i
    return middle


def _pieces(text: str) -> list[tuple[str, float]]:
    """Pieces that fit one pass of the model, with the pause after each."""
    out, rest = [], text.strip()
    while rest:
        cut, pause = len(rest), 0.0
        if cut > _LONGEST:
            cut = _LONGEST
            for pattern, gap in _CUTS:
                ends = [m.end() for m in pattern.finditer(rest, 0, _LONGEST + 1)]
                if ends:
                    cut, pause = ends[-1], gap
                    break
        piece, rest = rest[:cut].strip(), rest[cut:].strip()
        if re.search(r"[^\W\d_]", piece):
            if piece.rstrip("\"')")[-1:] not in (".", "!", "?"):
                piece = piece.rstrip(",;:- ") + "."
            out.append((piece, pause))
    return out[:-1] + [(out[-1][0], 0.0)] if out else []


def _word_of_letters(text: str):
    starts = [
        i for i, c in enumerate(text) if c != " " and (i == 0 or text[i - 1] == " ")
    ] or [0]
    edges = [0, *starts[1:], len(text)]
    n = np.diff(edges)
    return np.repeat(np.arange(len(n)), n), np.repeat(edges[:-1], n)


def _schedule(word, start, duration):
    """Which word each frame belongs to, and the positions of letters and frames along the text."""
    n = word[-1] + 1
    frames = np.zeros(n)
    np.add.at(frames, word, duration)
    frames = np.clip(np.round(frames), 1, 250).astype(np.int64)
    total = min(int(frames.sum()), 3000)
    of_frame = np.repeat(np.arange(n), frames)[:total]
    within = (
        (np.arange(total) - (np.cumsum(frames) - frames)[of_frame]) / frames[of_frame]
    ).astype(np.float32)
    c = np.maximum(duration, 1e-4).astype(np.float32)
    end = np.cumsum(c)
    before, whole = end - c, np.zeros(n, np.float32)
    np.add.at(whole, word, c)
    centre = np.clip(
        (end - before[start] - 0.5 * c) / np.maximum(whole[word], 1e-8), 0, 1
    )
    length = np.maximum(np.bincount(word, minlength=n).astype(np.float32), 1)
    offset = np.cumsum(length) - length
    return (
        of_frame,
        (offset[word] + centre * length[word]).astype(np.float32),
        (offset[of_frame] + within * length[of_frame]).astype(np.float32),
    )


class Voice:
    """EMA Lightning, one synthetic voice at 48 kHz. ``stream`` yields blocks as soon as they are ready."""

    SAMPLE_RATE = 48000
    _HOP, _CONTEXT, _WINDOW, _FIRST = 1920, 8, 100, 12

    def __init__(self, native: Path, model: Path, vocab: list[str], threads: int = 4):
        from normalizer_tr import Normalizer

        self._number = {c: i for i, c in enumerate(vocab) if len(c) == 1}
        self._normalizer = Normalizer()
        self._lib = _bind(
            load_library(native, "ema"),
            {
                "ema_yukle": (_P, [_S, _I, _I, _I]),
                "ema_metin": (_I, [_P, _P, _I, _P, _P]),
                "ema_ses": (_I, [_P] * 6 + [_I, _I, _P, _P]),
                "ema_coz": (_I, [_P, _P, _I, _P]),
            },
        )
        self._model = self._lib.ema_yukle(str(model).encode(), 0, 0, threads)
        if not self._model:
            raise EngineError("could not load the voice")
        self._lock = threading.Lock()

    def _call(self, name, *args):
        with self._lock:
            if getattr(self._lib, name)(self._model, *args):
                raise EngineError("the voice failed")

    def _spoken(self, text: str) -> str:
        try:
            return self._normalizer.normalize(
                text, ambiguity_policy="fallback"
            ).normalized_text
        except Exception as e:  # keep the words rather than lose the sentence
            words = text.split()
            if getattr(e, "code", None) != "limit_exceeded" or len(words) < 2:
                return text
            middle = _middle(words)
            halves = words[:middle], words[middle:]
            return " ".join(self._spoken(" ".join(h)) for h in halves)

    def letters(self, text: str) -> str:
        """The text as the model reads it: numbers and symbols in words, its own alphabet."""
        text = _UNSAFE.sub(" ", fix_numbers(text)).strip()
        out = []
        for ch in (
            self._spoken(text).translate(_TYPOGRAPHY).lower() if text else ""
        ):
            if ch not in "çğıöşü":
                ch = "".join(
                    c
                    for c in unicodedata.normalize("NFKD", ch)
                    if not unicodedata.combining(c)
                )
            out.append(ch if ch and all(c in self._number for c in ch) else " ")
        return re.sub(r"\s+", " ", "".join(out)).strip()

    def _latents(self, piece: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Latents, and the frame at which each word ends."""
        word, start = _word_of_letters(piece)
        ids = np.array([self._number[c] for c in piece], np.int32)
        hidden = np.empty((len(ids), 224), np.float32)
        duration = np.empty(len(ids), np.float32)
        self._call(
            "ema_metin",
            ids.ctypes.data,
            len(ids),
            hidden.ctypes.data,
            duration.ctypes.data,
        )
        of_frame, letters, frames = _schedule(word, start, duration)
        n = len(of_frame)
        noise = np.random.default_rng(seed).standard_normal((4, n, 64), np.float32)
        inputs = [
            np.ascontiguousarray(x, t)
            for x, t in (
                (hidden, np.float32),
                (letters, np.float32),
                (frames, np.float32),
                (word, np.int32),
                (of_frame, np.int32),
            )
        ]
        out = np.empty((n, 64), np.float32)
        self._call(
            "ema_ses",
            *(x.ctypes.data for x in inputs),
            len(word),
            n,
            noise.ctypes.data,
            out.ctypes.data,
        )
        return out, np.cumsum(np.bincount(of_frame))

    def words_heard(self, text: str, word_ends: list[float], seconds: float) -> int:
        """How many words of ``text`` had been heard after ``seconds``. ``word_ends`` comes from ``stream``.

        A word counts once half of it was played: a recognizer then mostly still gets it.

        A number is several spoken words, so the words of the text are counted in the form that is read.
        """
        ends = np.array([0.0, *word_ends])
        middles = (ends[:-1] + ends[1:]) / 2
        spoken = int(np.searchsorted(middles, seconds, side="right"))
        written = text.split()
        for n in range(len(written), 0, -1):
            if len(self.letters(" ".join(written[:n])).split()) <= spoken:
                return n
        return 0

    def stream(
        self,
        text: str,
        *,
        seed: int = 0,
        stopped: Callable[[], bool] = lambda: False,
        word_ends: list[float] | None = None,
    ) -> Iterator[np.ndarray]:
        """``word_ends`` is filled with the second at which each spoken word ends."""
        begin = 0.0
        for k, (piece, pause) in enumerate(_pieces(self.letters(text))):
            if stopped():
                return
            latents, ends = self._latents(piece, seed + k)
            total, s = len(latents), 0
            second = self.SAMPLE_RATE / self._HOP
            if word_ends is not None:
                word_ends.extend((begin + ends / second).tolist())
            begin += total / second + int(pause * self.SAMPLE_RATE) / self.SAMPLE_RATE
            while s < total and not stopped():
                e = min(total, s + (self._FIRST if s == k == 0 else self._WINDOW))
                a, b = max(0, s - self._CONTEXT), min(total, e + self._CONTEXT)
                block = np.ascontiguousarray(latents[a:b])
                x = np.empty(len(block) * self._HOP, np.float32)
                self._call("ema_coz", block.ctypes.data, len(block), x.ctypes.data)
                yield x[(s - a) * self._HOP : (e - a) * self._HOP]
                s = e
            if pause:
                yield np.zeros(int(pause * self.SAMPLE_RATE), np.float32)
