"""Collects the engine libraries of one system and notes their checksums for sedalib.

python native/pack.py BUILD_CUDA BUILD_AVX512 OUT      OUT ends with win-x64 or linux-x64
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

CPU = ("ggml-cpu", "seda", "ema", "bicim")
SHARED = ("ggml-base", "ggml-cuda", "ggml", "llama", "mtmd", "tb")
ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "src" / "sedalib" / "live" / "engine.json"


def take(build: Path, names, out: Path) -> None:
    out.mkdir(parents=True)
    for name in names:
        # Only the names that are asked for at run time: name.dll, or libname.so.1 for the versioned ones, or libname.so
        files = (f"{name}.dll", f"lib{name}.so.1", f"lib{name}.so")
        file = next(f for f in files if (build / "bin" / f).is_file())
        shutil.copy(build / "bin" / file, out / file)


def main() -> None:
    cuda, avx512, out = map(Path, sys.argv[1:])
    take(cuda, SHARED, out)
    take(cuda, CPU, out / "avx2")
    take(avx512, CPU, out / "avx512")
    shutil.copytree(ROOT / "native" / "licenses", out / "licenses")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = manifest["files"][out.name] = {}
    for f in sorted(p for p in out.rglob("*") if p.is_file()):
        name = f.relative_to(out).as_posix()
        files[name] = hashlib.sha256(f.read_bytes()).hexdigest()
        print(f"{f.stat().st_size / 1e6:8.2f} MB  {files[name]}  {name}")
    text = json.dumps(manifest, indent=2) + "\n"
    MANIFEST.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
