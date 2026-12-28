"""Old and new engine libraries on the same spoken questions: memory, loading, speed and the times a user notices.

python native/compare.py --new engine/win-x64 [--old FOLDER] [--rounds 2] [--out compare]

Three variants run one after the other, each in a process of its own, first with a cold and then with a warm disk cache:

old     the libraries in --old, by default the published ones
prompt  the libraries in --new
disk    the libraries in --new, with embeddings_on_disk

The questions are spoken once by the model's own voice and played to every variant in real time, first without and
then with a long conversation before them. SEDA_LIVE_MODEL is a local model folder. Close other programs first: they
change the times.
"""

import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

import numpy as np

from sedalib.live import _GEMMA
from sedalib.live.realtime import Resampler
from sedalib.live.session import LiveAssistant, LiveSession

VARIANTS = ("old", "prompt", "disk")
RATE, BLOCK = 16000, 512
QUESTIONS = [
    "Türkiye'nin en uzun nehri hangisidir?",
    "Bir kilo elma otuz lira, üç buçuk kilo elma kaç lira eder?",
    "Gökyüzü neden mavi görünür?",
    "İstanbul hangi yılda fethedildi?",
    "Saatte doksan kilometre giden bir araba iki yüz yirmi beş kilometreyi kaç saatte alır?",
    "Fotosentez nedir, kısaca anlatır mısın?",
    "Kaç tane asal sayı yirmiden küçüktür?",
    "Mevlana hangi şehirde yaşadı?",
    "Su kaç derecede kaynar, yüksekte neden değişir?",
    "Bugün salı ise yüz gün sonra hangi gün olur?",
    "Ay tutulması nasıl olur?",
    "Kırmızı ile sarıyı karıştırınca hangi renk çıkar?",
    "Cumhuriyet ne zaman ilan edildi?",
    "Bir dikdörtgenin kenarları yedi ve on iki santimetre, alanı kaçtır?",
    "Kediler neden mırlar?",
    "En büyük gezegen hangisidir?",
    "Beş kişi bir işi on günde bitirirse on kişi kaç günde bitirir?",
    "Kahve uykuyu neden kaçırır?",
]
WITH_HISTORY = 6  # of the questions are asked again after this conversation
HISTORY = [
    (
        f"{topic} hakkında ne biliyorsun?",
        (
            f"{topic} çok geniş bir konu. Önce temel kavramlara bakmak gerekir, sonra günlük hayattaki örneklere"
            " geçilir. Uzmanlar bu alanda uzun yıllardır çalışıyor ve her yıl yeni sonuçlar yayımlıyor. İstersen"
            " tarihinden, bugünkü durumundan ya da en çok merak edilen sorulardan başlayabiliriz."
        ),
    )
    for topic in (
        "Astronomi",
        "Mutfak kültürü",
        "Deniz canlıları",
        "Demir yolları",
        "Satranç",
        "Arıcılık",
        "Mimarlık",
        "Dağcılık",
        "Resim sanatı",
        "Hava durumu",
        "Matematik tarihi",
        "Bahçe bakımı",
    )
]
ROWS = [
    ("load", "start-up, s", 1),
    ("ram", "memory at the end, MB", 0),
    ("ram_loaded", "memory after start-up, MB", 0),
    ("gpu", "graphics memory in use, MB", 0),
    ("speed", "thinking, tokens/s", 1),
    ("sound", "first sound, ms", 0),
    ("answer", "answer, ms", 0),
    ("answer_history", "answer after a long conversation, ms", 0),
]


def memory() -> float:
    """MB of this process that are in memory, mapped files included."""
    if sys.platform != "win32":
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1024

    class Counters(C.Structure):
        _fields_ = [("cb", C.c_uint32), ("faults", C.c_uint32)] + [
            (n, C.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")
        ]

    counters = Counters(cb=C.sizeof(Counters))
    kernel = C.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = C.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
    if not kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), C.byref(counters), counters.cb
    ):
        raise OSError("no memory counters")
    return counters.now / 2**20


def graphics_memory() -> float:
    """MB in use on the card, by every program."""
    ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    try:
        return float(subprocess.check_output(ask, text=True).split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return float("nan")


def cool(path: Path) -> None:
    """Ask the system to forget what it has cached of a file. The start-up time shows whether it did."""
    if sys.platform != "win32":
        with open(path, "rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = C.c_void_p
    kernel.CreateFileW.argtypes = [C.c_wchar_p, C.c_uint32, C.c_uint32, C.c_void_p]
    kernel.CreateFileW.argtypes += [C.c_uint32, C.c_uint32, C.c_void_p]
    kernel.CloseHandle.argtypes = [C.c_void_p]
    # read, shared for reading, existing file; opening it unbuffered drops its cached pages
    h = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x20000000, None)
    if h == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    kernel.CloseHandle(h)


def load(native: str | None, on_disk: bool) -> LiveAssistant:
    local, options = os.environ.get("SEDA_LIVE_MODEL"), {"embeddings_on_disk": on_disk}
    if local:
        return LiveAssistant(local, native, **options)
    return LiveAssistant.from_pretrained(native=native, **options)


def speak(assistant: LiveAssistant, out: Path) -> None:
    sounds = {}
    for i, question in enumerate(QUESTIONS):
        x = np.concatenate(list(assistant.voice.stream(question)))
        sounds[str(i)] = Resampler(1, 3)(x)
    np.savez(out, **sounds)


def ask(assistant: LiveAssistant, sound: np.ndarray, history=()) -> dict:
    """Play a question in real time, then silence until the answer is complete."""
    over, got = threading.Event(), {}

    def emit(name, **d):
        if name in ("done", "error", "not_speech", "discarded"):
            got.update(d.get("times") or {"failed": d.get("message", name)})
            over.set()

    session = LiveSession(assistant, emit)
    session.history = list(history)
    began, quiet = time.perf_counter(), np.zeros(BLOCK, np.float32)
    for n in range(4000):  # two minutes at most
        if over.is_set():
            break
        block = sound[n * BLOCK : (n + 1) * BLOCK]
        time.sleep(max(0, began + n * BLOCK / RATE - time.perf_counter()))
        session.push(block if len(block) == BLOCK else quiet)
    session.close()
    return got or {"failed": "no answer"}


def run(native: str | None, on_disk: bool, sounds: Path) -> dict:
    began = time.perf_counter()
    assistant = load(native, on_disk)
    result = {"load": time.perf_counter() - began, "ram_loaded": memory()}
    if not sounds.is_file():
        speak(assistant, sounds)
    with np.load(sounds) as f:
        spoken = [f[str(i)] for i in range(len(QUESTIONS))]
    result["turns"] = [ask(assistant, x) for x in spoken]
    result["after"] = [ask(assistant, x, HISTORY) for x in spoken[:WITH_HISTORY]]
    return {**result, "ram": memory(), "gpu": graphics_memory()}


def numbers(results: list[dict], key: str) -> list[float]:
    turns = [t for r in results for t in r["turns"]]
    if key == "answer_history":
        turns, key = [t for r in results for t in r["after"]], "answer"
    if key in ("speed", "sound", "answer"):
        name = {"answer": "answerSound"}.get(key, key)
        return [t[name] for t in turns if name in t]
    return [r[key] for r in results]


def table(results: dict[str, list[dict]]) -> str:
    lines = [
        "| | " + " | ".join(results) + " |",
        "| --- |" + " --- |" * len(results),
    ]
    for key, title, digits in ROWS:
        cells = []
        for r in results.values():
            x = numbers(r, key)
            worst = (min if key == "speed" else max)(x, default=float("nan"))
            middle = median(x) if x else float("nan")
            cells.append(f"{middle:.{digits}f} ({worst:.{digits}f})")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    failed = [
        str(sum("failed" in t for x in r for t in x["turns"] + x["after"]))
        for r in results.values()
    ]
    return "\n".join(
        [*lines, "| questions without an answer | " + " | ".join(failed) + " |"]
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--new", required=True)
    p.add_argument("--old")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("compare"))
    p.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    p.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    sounds = a.out / "questions.npz"
    if a.variant:
        native = a.old if a.variant == "old" else a.new
        result = run(native, a.variant == "disk", sounds)
        a.result.write_text(json.dumps(result), encoding="utf-8")
        return

    a.out.mkdir(parents=True, exist_ok=True)
    local = os.environ.get("SEDA_LIVE_MODEL")
    results: dict[str, list[dict]] = {}
    for n in range(a.rounds):
        # The order turns around, so that a computer that gets warmer favours nobody
        for variant in VARIANTS if n % 2 == 0 else VARIANTS[::-1]:
            for cache in ("cold", "warm"):
                if cache == "cold" and local:
                    cool(Path(local) / _GEMMA)
                elif cache == "cold":
                    from huggingface_hub import hf_hub_download

                    from sedalib.live import DEFAULT_REPO_ID

                    # the snapshot holds links on some systems, and the cache belongs to the file behind them
                    cool(Path(hf_hub_download(DEFAULT_REPO_ID, _GEMMA)).resolve())
                file = a.out / f"{n}-{variant}-{cache}.json"
                command = [sys.executable, __file__, "--new", a.new, "--out", a.out]
                command += ["--variant", variant, "--result", file]
                command += ["--old", a.old] if a.old else []
                print(f"round {n + 1}: {variant}, {cache} cache", flush=True)
                subprocess.run([str(x) for x in command], check=True)
                result = json.loads(file.read_text(encoding="utf-8"))
                results.setdefault(f"{variant}, {cache}", []).append(result)
    names = [f"{v}, {c}" for v in VARIANTS for c in ("cold", "warm")]
    text = table({k: results[k] for k in names})
    (a.out / "table.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nmedian (worst) of {a.rounds} rounds\n\n{text}")


if __name__ == "__main__":
    main()
