"""The OpenAI Realtime translation, with a stand-in for the session."""

import base64
from types import SimpleNamespace

import numpy as np
import pytest

from sedalib.live import realtime
from sedalib.live.audio import Voice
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
    s.emit("user", turn=1, text="Soru?", image=False)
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
    assert s.calls == [("heard", 1, {0: 0.05})]


def test_a_short_stop_word_stops_the_client(connection):
    s = connection.session
    s.emit("listening")
    s.emit("user", turn=1, text="Soru?", image=False)
    s.emit("stopped", turn=1)
    names = kinds(connection)
    assert names.count("input_audio_buffer.speech_started") == 2
    done = next(e for e in connection.sent if e["type"] == "response.done")
    assert done["response"]["status"] == "cancelled"


def test_cancel_is_not_reported_as_speech(connection):
    s = connection.session
    s.emit("listening")
    s.emit("user", turn=1, text="Soru?", image=False)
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
        {"audio": {"output": {"speed": 1.5}}},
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


def test_talker_and_answer_are_items_of_their_own(connection):
    s = connection.session
    s.emit("user", turn=1, text="Soru?", image=False)
    second = np.zeros(48000, np.float32)
    for part, source in enumerate(["talker", "reasoner", "reasoner"]):
        s.emit(
            "say", turn=1, part=part, text="Söz.", kind="", source=source, times={}
        )
        s.emit("audio", turn=1, part=part, samples=second)
    s.emit("done", turn=1, times={})
    done = connection.sent[-1]["response"]
    assert [i["seda_role"] for i in done["output"]] == ["talker", "reasoner"]
    assert done["output"][1]["content"][0]["transcript"] == "Söz. Söz."
    connection.handle(
        {
            "type": "conversation.item.truncate",
            "item_id": done["output"][1]["id"],
            "content_index": 0,
            "audio_end_ms": 1500,
        }
    )
    assert s.calls == [("heard", 1, {0: 1.0, 1: 1.5, 2: 0.5})]


def test_thoughts_only_on_request(connection):
    s = connection.session
    for ask in (False, True):
        if ask:
            connection.handle(
                {"type": "session.update", "session": {"seda": {"reasoning": True}}}
            )
        s.emit("user", turn=1, text="Soru?", image=False)
        s.emit("thought", turn=1, text="Bir", end=False)
        s.emit("thought", turn=1, text="Bir iki", end=True)
        s.emit("done", turn=1, times={})
        thoughts = [e for e in connection.sent if "reasoning" in e["type"]]
        assert [e.get("delta") for e in thoughts] == (
            ["Bir", " iki", None] if ask else []
        )


def test_only_the_heard_part_stays_in_history():
    class Reader:  # "4" is read as two words
        letters = staticmethod(lambda text: text.replace("4", "otuz dört"))
        words_heard = Voice.words_heard

    session = SimpleNamespace(spoken=True, a=SimpleNamespace(voice=Reader()))
    turn = Turn(session, 1, [], 1.0)
    turn.parts = [
        {"text": "Bakıyorum.", "kind": "filler", "samples": 48000, "number": 0},
        {
            "text": "Bir iki 4 beş.",
            "number": 1,
            "ends": [0.3, 0.7, 1.0, 1.4, 2.0],
            "kind": "answer",
            "samples": 96000,
            "start": 6.0,
            "whole": True,
        },
    ]
    for seconds, heard in [
        (0.1, ""),
        (0.9, "Bir iki…"),
        (1.3, "Bir iki 4…"),
        (2.0, "Bir iki 4 beş."),
    ]:
        turn.played = {0: 1.0, 1: seconds}
        assert turn.heard_answer() == heard
