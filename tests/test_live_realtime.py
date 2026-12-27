"""The OpenAI Realtime translation, with a stand-in for the session."""

import base64
from types import SimpleNamespace

import numpy as np
import pytest

from sedalib.live import realtime
from sedalib.live.session import Turn


class FakeSession:
    def __init__(self, assistant, emit):
        self.emit, self.calls = emit, []
        self.spoken, self.instructions = True, ""
        self.detector = SimpleNamespace(silence=500)

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, *a))


@pytest.fixture
def connection(monkeypatch):
    monkeypatch.setattr(realtime, "LiveSession", FakeSession)
    sent = []
    c = realtime.RealtimeConnection(None, sent.append)
    c.sent = sent
    return c


def kinds(connection):
    return [e["type"] for e in connection.sent]


def test_spoken_turn(connection):
    s = connection.session
    s.emit("listening")
    s.emit("user", turn=1, text="Soru?")
    s.emit("say", turn=1, part=0, text="Cevap.", kind="answer", source="x", times={})
    s.emit("audio", turn=1, part=0, samples=np.zeros(4800, np.float32))
    s.emit("done", turn=1, times={})
    names = kinds(connection)
    order = [
        "input_audio_buffer.speech_started",
        "input_audio_buffer.committed",
        "response.created",
        "response.output_audio_transcript.delta",
        "response.output_audio.delta",
        "response.done",
    ]
    assert [n for n in names if n in order] == order
    audio = next(
        e for e in connection.sent if e["type"] == "response.output_audio.delta"
    )
    assert len(base64.b64decode(audio["delta"])) == 2 * 2400
    connection.handle(
        {
            "type": "conversation.item.truncate",
            "item_id": audio["item_id"],
            "content_index": 0,
            "audio_end_ms": 50,
        }
    )
    assert s.calls == [("heard", 1, 0.05)]


def test_a_short_stop_word_stops_the_client(connection):
    s = connection.session
    s.emit("listening")
    s.emit("user", turn=1, text="Soru?")
    s.emit("stopped", turn=1)
    names = kinds(connection)
    assert names.count("input_audio_buffer.speech_started") == 2
    done = next(e for e in connection.sent if e["type"] == "response.done")
    assert done["response"]["status"] == "cancelled"


def test_cancel_is_not_reported_as_speech(connection):
    s = connection.session
    s.emit("listening")
    s.emit("user", turn=1, text="Soru?")
    s.__dict__["pause"] = lambda: s.emit("stopped", turn=1)
    connection.handle({"type": "response.cancel"})
    names = kinds(connection)
    assert names.count("input_audio_buffer.speech_started") == 1
    done = connection.sent[-1]["response"]
    assert done["status_details"]["reason"] == "client_cancelled"


@pytest.mark.parametrize(
    "session",
    [
        {"tools": [{"type": "function", "name": "x"}]},
        {"audio": {"output": {"voice": "marin"}}},
        {"audio": {"input": {"format": {"type": "audio/pcmu"}}}},
        {"temperature": 0.2},
    ],
)
def test_unsupported_settings_change_nothing(connection, session):
    before = connection.config
    connection.handle(
        {"type": "session.update", "session": {"instructions": "x", **session}}
    )
    assert connection.sent[-1]["type"] == "error"
    assert connection.config is before


def test_only_the_heard_part_stays_in_history():
    turn = Turn(SimpleNamespace(spoken=True), 1, [], 1.0)
    turn.parts = [
        {"text": "Bakıyorum.", "kind": "filler", "samples": 48000, "start": 5.0},
        {
            "text": "Bir iki üç dört.",
            "kind": "answer",
            "samples": 96000,
            "start": 6.0,
            "whole": True,
        },
    ]
    turn.heard_seconds = 2.0
    assert turn.heard_answer() == "Bir iki…"
    turn.heard_seconds = 3.0
    assert turn.heard_answer() == "Bir iki üç dört."
    turn.heard_seconds = 0.5
    assert turn.heard_answer() == ""
