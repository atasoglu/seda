"""ctypes binding of the native engine: one Gemma, one context, all sequences decoded in shared batches.

The LoRA adapter is scaled per sequence (a small llama.cpp patch), so a request with the adapter and one without it
run in the same batch.
"""

import ctypes as C
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

_P, _S, _I, _F = C.c_void_p, C.c_char_p, C.c_int, C.c_float
_LONG_P = C.POINTER(C.c_long)
_FUNCTIONS = {
    "tg_yukle": (_P, [_S, _S]),
    "tg_lora": (_I, [_P, _S]),
    "tg_ses": (_I, [_P, _S, _I, _I]),
    "tg_isaret": (_S, [_P]),
    "tg_baglam": (_P, [_P, _I, _I, _I, _I, _F]),
    "tg_baslik": (_I, [_P, _I, _I, _P, _P, _I]),
    "tg_hazir": (_I, [_P, _I]),
    "tg_iste": (_P, [_P, _S, _P, _I, C.c_uint64, _I, _F, C.c_uint32, _I]),
    "tg_karar": (_I, [_P, _P, _I]),
    "tg_al": (_I, [_P, C.POINTER(_I), _I, _I]),
    "tg_birak": (None, [_P]),
    "tg_parca": (_I, [_P, _I, _P, _I]),
    "tg_sayac": (None, [_P, _LONG_P, _LONG_P]),
    "tg_hata": (_S, []),
}


class EngineError(RuntimeError):
    pass


def load_library(native: Path, name: str) -> C.CDLL:
    """Open an engine library from ``native``. All of them share the ggml libraries in that folder."""
    native = Path(native).resolve()
    if sys.platform != "win32":
        return C.CDLL(str(native / f"lib{name}.so"))
    os.add_dll_directory(str(native))
    for folder in os.environ["PATH"].split(os.pathsep):
        if "CUDA" in folder and os.path.isdir(folder):
            os.add_dll_directory(folder)
    for shared in ("ggml-base", "ggml-cpu", "ggml-cuda", "ggml", "llama", "mtmd"):
        if (native / f"{shared}.dll").is_file():
            C.CDLL(str(native / f"{shared}.dll"))
    return C.CDLL(str(native / f"{name}.dll"))


class Engine:
    def __init__(self, native: Path, model: Path, adapter: Path):
        native = Path(native).resolve()
        self._lib = load_library(native, "tb")
        for name, (result, arguments) in _FUNCTIONS.items():
            f = getattr(self._lib, name)
            f.restype, f.argtypes = result, arguments
        self._model = self._lib.tg_yukle(str(model).encode(), str(native).encode())
        self._check(self._model)
        self._check(self._lib.tg_lora(self._model, str(adapter).encode()) == 0)

    def _check(self, ok) -> None:
        if not ok:
            raise EngineError(self._lib.tg_hata().decode())

    def load_vision(self, path: Path, tokens: int, threads: int = 4) -> str:
        """Load the image encoder, also while the engine runs. Returns the marker that stands for an image."""
        self._check(
            self._lib.tg_ses(self._model, str(path).encode(), threads, tokens) == 0
        )
        return self._lib.tg_isaret(self._model).decode()

    def group(
        self,
        context: int,
        sequences: int,
        *,
        adapter: float = 0.0,
        batch: int = 512,
        threads: int = 4,
    ):
        """Sequences that share one adapter setting. All groups are opened before ``start``."""
        g = self._lib.tg_baglam(
            self._model, context, sequences, batch, threads, adapter
        )
        self._check(g)
        return g

    def start(self, layer: int, token: int, weight: np.ndarray, bias: np.ndarray):
        """Attach the linear classifier that reads ``layer`` at the last ``token`` of a prompt, and open the context."""
        w, b = (np.ascontiguousarray(x, np.float32) for x in (weight, bias))
        self._check(
            self._lib.tg_baslik(
                self._model, layer, token, w.ctypes.data, b.ctypes.data, len(b)
            )
            == 0
        )
        self._check(self._lib.tg_hazir(self._model, 0) == 0)

    def generate(
        self,
        group,
        prompt: str,
        limit: int,
        *,
        temperature: float = 0.0,
        seed: int = 0,
        stopped: Callable[[], bool] = lambda: False,
        on_scores: Callable[[list[float]], None] | None = None,
        image: tuple[int, bytes] | None = None,
    ) -> Iterator[bytes]:
        """Stream the pieces of the generated tokens. The request joins the running batch at once.

        ``image`` is a number of its own and a JPEG or PNG; it is encoded once for each number.
        """
        number, media = 0, np.zeros(0, np.float32)
        if image:
            number, raw = image
            raw = np.uint32(len(raw)).tobytes() + raw + bytes(-len(raw) % 4)
            media = np.frombuffer(raw, np.float32).copy()
        request = self._lib.tg_iste(
            group,
            prompt.encode(),
            media.ctypes.data if image else None,
            len(media),
            number,
            limit,
            temperature,
            seed,
            on_scores is not None,
        )
        self._check(request)
        tokens, scores, piece = (_I * 64)(), (_F * 8)(), C.create_string_buffer(256)
        try:
            while not stopped():
                n = self._lib.tg_al(request, tokens, 64, 20)
                if on_scores and (k := self._lib.tg_karar(request, scores, 8)):
                    on_scores(list(scores[:k]))
                    on_scores = None
                if n == -1:
                    return
                self._check(n != -2)
                for t in tokens[:n]:
                    size = self._lib.tg_parca(self._model, t, piece, 256)
                    yield piece.raw[: max(size, 0)]
        finally:
            self._lib.tg_birak(request)

    def steps(self) -> tuple[int, int]:
        """Decoding steps so far, and how many of them served more than one sequence."""
        a, b = C.c_long(), C.c_long()
        self._lib.tg_sayac(self._model, C.byref(a), C.byref(b))
        return a.value, b.value
