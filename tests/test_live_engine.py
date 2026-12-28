"""Finding the engine libraries, without a network and without loading any."""

import hashlib
import json

import pytest

from sedalib.live import engine


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A repository with an engine for Linux."""
    files = {
        n: n.encode() for n in ("libtb.so", "avx2/libseda.so", "avx512/libseda.so")
    }
    base = tmp_path / "native" / "1" / "linux-x64"
    for name, data in files.items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(data)
    manifest = {
        "repo_id": "a/b",
        "revision": "abc",
        "version": "1",
        "files": {
            "linux-x64": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}
        },
    }
    path = tmp_path / "engine.json"
    path.write_text(json.dumps(manifest))
    asked = {}

    def download(repo_id, **options):
        asked.update(repo_id=repo_id, **options)
        return tmp_path

    monkeypatch.setattr(engine, "_MANIFEST", path)
    monkeypatch.setattr(engine, "download", download)
    monkeypatch.setattr(engine.sys, "platform", "linux")
    monkeypatch.setattr(engine.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(engine, "cpu_kind", lambda: "avx2")
    return base, asked


def test_only_the_files_of_this_processor(hub):
    base, asked = hub
    assert engine.download_engine() == base
    assert asked["revision"] == "abc"
    assert asked["files"] == [
        "native/1/linux-x64/libtb.so",
        "native/1/linux-x64/avx2/libseda.so",
    ]


def test_damaged_file(hub):
    base, _ = hub
    (base / "libtb.so").write_bytes(b"x")
    with pytest.raises(engine.EngineError, match="damaged"):
        engine.download_engine()


def test_no_engine_for_this_system(hub, monkeypatch):
    monkeypatch.setattr(engine.platform, "machine", lambda: "arm64")
    with pytest.raises(engine.EngineError, match="native"):
        engine.download_engine()


@pytest.mark.parametrize("newer", [False, True])
def test_embeddings_on_disk(monkeypatch, newer):
    """Libraries from before the setting work as before, and say so when it is asked for."""
    asked = []
    library = type("Library", (), {})()
    for name in engine._FUNCTIONS:
        setattr(library, name, lambda *a: 0)
    library.tg_yukle = lambda *a: 1
    if newer:
        library.tg_diskten = asked.append
    monkeypatch.setattr(engine, "load_library", lambda *a: library)
    engine.Engine("native", "model", "adapter")
    if newer:
        engine.Engine("native", "model", "adapter", embeddings_on_disk=True)
        assert asked == [0, 1]
    else:
        with pytest.raises(engine.EngineError, match="on disk"):
            engine.Engine("native", "model", "adapter", embeddings_on_disk=True)
