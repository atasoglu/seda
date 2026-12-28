"""ctypes binding of the native engine: one Gemma, one context, all sequences decoded in shared batches.

The LoRA adapter is scaled per sequence (a small llama.cpp patch), so a request with the adapter and one without it
run in the same batch.
"""

import ctypes as C
import hashlib
import json
import os
import platform
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from ..hub import download

_MANIFEST = Path(__file__).parent / "engine.json"  # written by native/pack.py
_P, _S, _I, _F = C.c_void_p, C.c_char_p, C.c_int, C.c_float
_LONG_P = C.POINTER(C.c_long)
_FUNCTIONS = {
    "tg_yukle": (_P, [_S, _S]),
    "tg_lora": (_I, [_P, _S]),
    "tg_ses": (_I, [_P, _S, _I, _I]),
    "tg_isaret": (_S, [_P]),
    "tg_baglam": (_P, [_P, _I, _I, _I, _I, _F, _I]),
    "tg_baslik": (_I, [_P, _I, _I, _P, _P, _I]),
    "tg_hazir": (_I, [_P, _I]),
    "tg_iste": (_P, [_P, _S, _P, _I, C.c_uint64, _I, _F, C.c_uint32, _I, _I]),
    "tg_karar": (_I, [_P, _P, _I]),
    "tg_al": (_I, [_P, C.POINTER(_I), _I, _I]),
    "tg_birak": (None, [_P]),
    "tg_parca": (_I, [_P, _I, _P, _I]),
    "tg_sayac": (None, [_P, _LONG_P, _LONG_P]),
    "tg_okunan": (None, [_P, _LONG_P, _LONG_P]),
    "tg_hata": (_S, []),
}


class EngineError(RuntimeError):
    pass


def cpu_kind() -> str:
    """The libraries that depend on the processor come twice, for AVX2 and for AVX-512 with VNNI."""
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as has
    except ImportError:  # numpy 1
        from numpy.core._multiarray_umath import __cpu_features__ as has
    return "avx512" if has.get("AVX512_ICL") else "avx2"


def download_engine() -> Path:
    """The engine libraries for this computer, from the model's repository. Their checksums are part of sedalib."""
    system = {"win32": "win-x64", "linux": "linux-x64"}.get(sys.platform)
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    if system not in manifest["files"] or platform.machine() not in ("AMD64", "x86_64"):
        raise EngineError(
            "There are ready engine libraries only for Windows and Linux on x86-64. "
            "Build them from the folder native of the sedalib repository and pass native=..."
        )
    base = f"native/{manifest['version']}/{system}"
    other = "avx2/" if cpu_kind() == "avx512" else "avx512/"
    files = {
        name: checksum
        for name, checksum in manifest["files"][system].items()
        if not name.startswith(other)
    }
    root = download(
        manifest["repo_id"],
        revision=manifest["revision"],
        files=[f"{base}/{name}" for name in files],
    )
    for name, checksum in files.items():
        digest = hashlib.sha256()
        with open(root / base / name, "rb") as f:
            while piece := f.read(1 << 20):
                digest.update(piece)
        if digest.hexdigest() != checksum:
            raise EngineError(f"{root / base / name} is damaged. Delete it.")
    return root / base


def _nvidia_folders(kind: str) -> list[Path]:
    """Of the packages nvidia-cublas-cu12 and nvidia-cuda-runtime-cu12."""
    return [f.resolve() for p in sys.path for f in Path(p).glob(f"nvidia/*/{kind}")]


def load_library(native: Path, name: str) -> C.CDLL:
    """Open an engine library from ``native``. All of them share the ggml libraries in that folder."""
    native = Path(native).resolve()
    cpu = native / cpu_kind()
    folders = [cpu, native] if cpu.is_dir() else [native]

    def find(file: str) -> str | None:
        return next((str(f / file) for f in folders if (f / file).is_file()), None)

    if sys.platform == "win32":
        kind, pattern, last = "bin", "{}.dll", "{}.dll"
        path = [Path(p) for p in os.environ["PATH"].split(os.pathsep) if "CUDA" in p]
        for folder in [*folders, *_nvidia_folders(kind), *path]:
            if folder.is_dir():
                os.add_dll_directory(str(folder))
    else:
        pattern, last = "lib{}.so.1", "lib{}.so"
        for file in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"):
            for folder in _nvidia_folders("lib"):
                if (folder / file).is_file():
                    C.CDLL(str(folder / file), C.RTLD_GLOBAL)
                    break
    # Loaded in this order, each finds the ones before it by name, wherever they are
    try:
        for shared in ("ggml-base", "ggml-cpu", "ggml-cuda", "ggml", "llama", "mtmd"):
            if file := find(pattern.format(shared)):
                C.CDLL(file, C.RTLD_GLOBAL)
    except OSError as e:
        raise EngineError(
            f"{e}. The engine needs an NVIDIA graphics card with a current driver and CUDA 12: "
            'pip install "sedalib[live]" brings its libraries.'
        ) from e
    file = find(last.format(name))
    if not file:
        raise EngineError(f"{last.format(name)} is not in {native}")
    return C.CDLL(file)


class Engine:
    def __init__(
        self, native: Path, model: Path, adapter: Path, embeddings_on_disk: bool = False
    ):
        native = Path(native).resolve()
        self._lib = load_library(native, "tb")
        for name, (result, arguments) in _FUNCTIONS.items():
            f = getattr(self._lib, name)
            f.restype, f.argtypes = result, arguments
        if hasattr(self._lib, "tg_diskten"):
            self._lib.tg_diskten(int(embeddings_on_disk))
        elif embeddings_on_disk:
            raise EngineError(
                "These engine libraries cannot leave the embeddings on disk. Build newer ones."
            )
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
        kept: int = 0,
    ):
        """Sequences that share one adapter setting. All groups are opened before ``start``.

        ``kept`` is how many heads of earlier prompts stay in memory (see ``generate``).
        """
        g = self._lib.tg_baglam(
            self._model, context, sequences, batch, threads, adapter, kept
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
        keep: int = 0,
    ) -> Iterator[bytes]:
        """Stream the pieces of the generated tokens. The request joins the running batch at once.

        ``image`` is a number of its own and a JPEG or PNG; it is encoded once for each number.

        A prompt that begins like one before it in the group is read only from where the two part. ``keep``: the first
        characters of the prompt that later prompts will begin with; they stay in memory after the request. With a
        ``limit`` of 0 the prompt is read and nothing is generated.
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
            len(prompt[:keep].encode()),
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

    def prompt_tokens(self) -> tuple[int, int]:
        """Tokens of all prompts so far: how many were read, and how many were still in memory."""
        a, b = C.c_long(), C.c_long()
        self._lib.tg_okunan(self._model, C.byref(a), C.byref(b))
        return a.value, b.value
