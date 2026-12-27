"""Live model: rules and the order of a turn, with a stand-in for the engine."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from sedalib.live import LiveModel
from sedalib.live.detector import TurnDetector
from sedalib.live.session import LiveSession
from sedalib.live.text import (
    is_small_talk,
    is_stop,
    is_unclear_interruption,
    split_sentences,
    tidy,
)


def test_sentences():
    assert split_sentences("Bir. İki! Üç") == (["Bir.", "İki!"], "Üç")
    assert split_sentences("29. günde bitti. Son") == (["29. günde bitti."], "Son")
    assert tidy("- **Ağrı**  Dağı.") == "Ağrı Dağı."


@pytest.mark.parametrize(
    "text, expected",
    [("Merhaba, nasılsın?", True), ("Teşekkürler!", True), ("Tamam", False)],
)
def test_small_talk(text, expected):
    assert is_small_talk(text) is expected
    assert not is_small_talk(text + " Türkiye'nin başkenti neresi?")


class FakeEngine:
    """Each role waits until the other one has started: passes only if both run at the same time."""

    def __init__(self, scores):
        self.scores, self.both = scores, threading.Barrier(2, timeout=5)

    def steps(self):
        return 0, 0

    def generate(self, group, prompt, limit, *, on_scores=None, **options):
        if "<|think|>" in prompt:
            self.both.wait()
            on_scores(self.scores)
            pieces = ["Düşünce", "<channel|>", "Ağrı Dağı'dır. ", "Bitti.", "<turn|>"]
        elif "<sil>" in prompt:
            self.both.wait()
            pieces = ["Hemen ", "bakıyorum", ".", " fazlası"]
        else:
            pieces = ["Rica ederim.", "<turn|>"]
        for p in pieces:
            if options["stopped"]():
                return
            yield p.encode()


def model(scores):
    m = LiveModel.__new__(LiveModel)
    role = {"system_prompt": "x", "sampling": {"temperature": 0.0}}
    m.config = {
        "talker": role,
        "reasoner": {
            **role,
            "forced_prefix": "<|channel>thought\n",
            "max_thinking_tokens": 50,
        },
        "small_talk": {**role, "max_tokens": 60, "history_turns": 1},
    }
    m.router = {
        "labels": ["chat", "small_task", "think"],
        "thresholds": {"chat": 0.9},
    }
    m.engine, m._plain, m._talker = FakeEngine(scores), 0, 1
    return m


def test_talker_and_reasoner_start_together():
    events = list(model([0.1, 0.1, 0.8]).reply("En yüksek dağ hangisi?"))
    assert events[0].text == "think"
    assert [e.text for e in events if e.kind == "talker"] == ["Hemen bakıyorum."]
    assert [e.text for e in events if e.kind == "answer"] == [
        "Ağrı Dağı'dır.",
        "Bitti.",
    ]
    done = events[-1].info
    assert abs(done["talker_start"] - done["reasoner_start"]) < 0.1


def test_router_sends_small_talk_to_chat():
    events = list(model([0.95, 0.03, 0.02]).reply("Yardımın için minnettarım."))
    assert [(e.kind, e.text) for e in events[:-1]] == [
        ("route", "chat"),
        ("answer", "Rica ederim."),
    ]


def test_rule_answers_without_the_other_roles():
    events = list(model([0.0, 0.0, 1.0]).reply("Teşekkürler!"))
    assert events[0].info == {"by": "rule"}
    assert [e.text for e in events if e.kind == "answer"] == ["Rica ederim."]


def frames(detector, probabilities, busy=False):
    for i, p in enumerate(probabilities):
        detector.push(np.zeros(512, np.float32), i + 1.0, p, busy)


def test_turn_detector():
    seen = []
    d = TurnDetector(lambda name, **info: seen.append(name))
    frames(d, [0.9] * 20 + [0.0] * 6)
    assert seen[0] == "start" and seen[-1] == "prepare"
    frames(d, [0.9] * 3 + [0.0] * 16)
    assert [x for x in seen if x != "speech"][2:] == ["resume", "prepare", "end"]


def test_interruption_needs_clear_speech():
    seen = []
    d = TurnDetector(lambda name, **info: seen.append((name, info)))
    frames(d, [0.9] * 4 + [0.0] * 14, busy=True)
    assert [n for n, _ in seen] == ["duck", "brief", "duck"]
    frames(d, [0.95] * 12, busy=True)
    assert [i["interrupting"] for n, i in seen if n == "start"] == [True]


@pytest.mark.parametrize(
    "text, expected",
    [("Dur!", True), ("Tamam, yeter.", True), ("Durum nasıl?", False)],
)
def test_stop_words(text, expected):
    assert is_stop(text) is expected


@pytest.mark.parametrize(("given", "joined"), [(None, True), (("Soru?", None), False)])
def test_only_a_spoken_question_can_be_continued(given, joined):
    turn = SimpleNamespace(
        heard=threading.Event(),
        heard_answer=lambda: "",
        raw="Soru?",
        text="Soru?",
        image=None,
        stopped=False,
        cut_after=0.5,
        given=given,
    )
    turn.heard.set()
    session = SimpleNamespace(turn=turn, history=[], pending="")
    history, pending, _ = LiveSession.context(session)
    assert (pending, len(history)) == (("Soru?", 0) if joined else ("", 1))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mutsuz", True),
        ("husus", True),
        ("tuz", True),
        ("bu dur", True),
        ("bu neden", False),
        ("ankara", False),
        ("neden", False),
        ("susuz tarım", False),
    ],
)
def test_unclear_interruption(text, expected):
    assert is_unclear_interruption(text) is expected


def test_image_encoder_comes_from_the_hub(monkeypatch, tmp_path):
    asked = []

    def download(repo_id, *, revision, files):
        asked.append((repo_id, revision, files))
        (tmp_path / files[0]).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / files[0]).write_bytes(b"")
        return tmp_path

    monkeypatch.setattr("sedalib.live.download", download)
    m = LiveModel.__new__(LiveModel)
    m._loading, m.path, m.hub = threading.Lock(), tmp_path, ("a/b", "main")
    m.engine = SimpleNamespace(load_vision=lambda path, tokens: "<image>")
    m.load_vision()
    m.load_vision()
    assert m.marker == "<image>"
    assert [a[:2] for a in asked] == [("a/b", "main")]
