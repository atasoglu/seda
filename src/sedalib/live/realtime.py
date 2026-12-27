"""OpenAI Realtime (WebSocket) in front of a :class:`LiveSession`, for programs written with OpenAI's libraries.

Only a translation of events: turns, interruptions and answers come from the same session as everywhere else.
What is not supported is answered with an ``error`` event and never ignored silently.

Beyond the protocol: items of an answer carry ``seda_role`` (talker, filler, reasoner or chat), and with
``"seda": {"reasoning": true}`` in ``session.update`` the thoughts come as ``seda.reasoning.delta`` and ``.done``.
"""

import base64
import copy
import secrets
import threading
from collections.abc import Callable

import numpy as np

from .session import LiveAssistant, LiveSession

MODEL, RATE = "seda-live-v1", 24000
_PCM = {"type": "audio/pcm", "rate": RATE}
_VAD = {
    "type": "server_vad",
    "threshold": 0.5,
    "prefix_padding_ms": 300,
    "silence_duration_ms": 500,
    "create_response": True,
    "interrupt_response": True,
    "idle_timeout_ms": None,
}


def _id(kind: str) -> str:
    return f"{kind}_{secrets.token_hex(10)}"


class Unsupported(ValueError):
    def __init__(self, message: str, param: str | None = None, code="unsupported"):
        super().__init__(message)
        self.param, self.code = param, code


class Resampler:
    """Streaming conversion by ``up``/``down`` with a windowed sinc; blocks may have any length."""

    def __init__(self, up: int, down: int, half: int = 24):
        self.up, self.down, self.n = up, down, 2 * half
        width = max(up, down)
        t = np.arange(-half * width, half * width + 1) / width
        taps = np.sinc(t * 0.94) * 0.94 * np.hanning(len(t)) * up / width
        # phase p holds the taps for an output that lies p/up after an input sample
        pad = -len(taps) % up
        self.taps = np.pad(taps, (0, pad)).reshape(-1, up).T[:, ::-1]
        self.reset()

    def reset(self) -> None:
        self.tail = np.zeros(self.taps.shape[1] - 1, np.float32)
        self.at = 0  # position of the next output, in 1/up input samples

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buffer = np.concatenate([self.tail, x])
        width, total = self.taps.shape[1], len(x) * self.up
        at = np.arange(self.at, total, self.down)
        self.at = (at[-1] + self.down if len(at) else self.at) - total
        self.tail = buffer[len(buffer) - width + 1 :]
        if not len(at):
            return np.zeros(0, np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(buffer, width)
        out = np.einsum("ij,ij->i", windows[at // self.up], self.taps[at % self.up])
        return out.astype(np.float32)


class RealtimeConnection:
    """``send(event)`` takes a dict and is called from several threads, one at a time."""

    def __init__(self, assistant: LiveAssistant, send: Callable[[dict], None]):
        self._send, self._lock = send, threading.RLock()
        self.session = LiveSession(assistant, self._on)
        self.config = {
            "type": "realtime",
            "object": "realtime.session",
            "id": _id("sess"),
            "model": MODEL,
            "output_modalities": ["audio"],
            "instructions": "",
            "tools": [],
            "tool_choice": "auto",
            "max_output_tokens": "inf",
            "audio": {
                "input": {
                    "format": dict(_PCM),
                    "transcription": None,
                    "noise_reduction": None,
                    "turn_detection": dict(_VAD),
                },
                "output": {"format": dict(_PCM), "voice": "seda", "speed": 1.0},
            },
        }
        self._down, self._out = Resampler(2, 3), Resampler(1, 2)
        self._received = 0  # samples at 24 kHz
        self._buffer: list[np.ndarray] = []  # manual turns only, 16 kHz
        self._waiting: dict = {}  # what the next response answers
        self._last_item: str | None = None
        self._speech: str | None = None  # item of the running utterance
        self._asked: str | None = None  # item that ask() is answering
        self._response: dict | None = None
        self._items: dict[str, dict] = {}  # of answers: turn, and seconds of each part
        self._cancelling = False
        self._image: str | None = None  # item of the last image
        self._event("session.created", session=self.config)

    def close(self) -> None:
        self.session.close()

    def _event(self, kind: str, **d) -> None:
        with self._lock:
            event = {"type": kind, "event_id": _id("event"), **d}
            self._send(copy.deepcopy(event))

    # --- events of the client
    def handle(self, event: dict) -> None:
        kind = event.get("type")
        name = "_do_" + str(kind).replace(".", "_")
        try:
            if not hasattr(self, name):
                raise Unsupported(f"'{kind}' is not supported.", "type")
            getattr(self, name)(event)
        except (Unsupported, KeyError, ValueError, TypeError, AttributeError) as e:
            known = isinstance(e, Unsupported)
            self._event(
                "error",
                error={
                    "type": "invalid_request_error",
                    "code": e.code if known else "invalid_value",
                    "message": str(e) if known else f"Malformed '{kind}': {e!r}",
                    "param": e.param if known else None,
                    "event_id": event.get("event_id"),
                },
            )

    def _do_session_update(self, event):
        new = copy.deepcopy(self.config)
        self._merge(new, event["session"], "session")
        vad = new["audio"]["input"]["turn_detection"]
        self.config = new
        self.session.instructions = new["instructions"]
        self.session.spoken = new["output_modalities"] == ["audio"]
        if vad:
            self.session.detector.silence = vad["silence_duration_ms"]
        else:
            self.session.mute()
        self._event("session.updated", session=self.config)

    def _merge(self, old: dict, new: dict, path: str) -> None:
        """Take over what is supported. All or nothing: the caller drops ``old`` when this raises."""
        for key, value in new.items():
            here = f"{path}.{key}"
            if key in ("object", "id", "model") or old.get(key) == value:
                if key == "model" and value != MODEL:
                    raise Unsupported(f"The only model is '{MODEL}'.", here)
                continue
            if key == "seda" and set(value or {}) <= {"reasoning"}:
                old[key] = {"reasoning": bool((value or {}).get("reasoning"))}
            elif key == "voice" and isinstance(value, str):
                pass  # there is one voice; the answer shows its name
            elif (
                key == "instructions"
                and isinstance(value, str)
                or key == "output_modalities"
                and value in (["audio"], ["text"])
            ):
                old[key] = value
            elif key in ("audio", "input", "output") and isinstance(value, dict):
                self._merge(old[key], value, here)
            elif key == "format" and value in (_PCM, {"type": "audio/pcm"}):
                old[key] = dict(_PCM)
            elif key == "transcription" and isinstance(value, dict | None):
                self._own_recognizer(value or {}, here)
                own = {"model": "seda-v0.2", "language": "tr"}
                old[key] = None if value is None else own
            elif key == "turn_detection" and value is None:
                old[key] = None
            elif key == "turn_detection" and value.get("type") == "server_vad":
                old[key] = {**_VAD, **value}
                self._check_vad(old[key], here)
            elif value is not None and value != []:
                raise Unsupported(f"'{here}' cannot be set to this value.", here)

    @staticmethod
    def _own_recognizer(value, path):
        for key, allowed in (("model", "seda-v0.2"), ("language", "tr")):
            if value.get(key) not in (None, allowed):
                raise Unsupported(f"Only '{allowed}' is supported.", f"{path}.{key}")
        if value.get("prompt"):
            raise Unsupported("A prompt is not supported.", f"{path}.prompt")

    @staticmethod
    def _check_vad(vad, path):
        for key, value in vad.items():
            here = f"{path}.{key}"
            if key == "silence_duration_ms":
                if not 200 <= value <= 3000:
                    raise Unsupported("Between 200 and 3000 ms.", here)
            elif value != _VAD.get(key):
                raise Unsupported(f"'{here}' cannot be changed.", here)

    @property
    def _manual(self) -> bool:
        return self.config["audio"]["input"]["turn_detection"] is None

    def _do_input_audio_buffer_append(self, event):
        raw = base64.b64decode(event["audio"], validate=True)
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        self._received += len(x)
        x = self._down(x)
        if self._manual:
            self._buffer.append(x)
        else:
            self.session.push(x)

    def _do_input_audio_buffer_clear(self, event):
        self._buffer = []
        self._speech = None
        self.session.mute()
        self._event("input_audio_buffer.cleared")

    def _do_input_audio_buffer_commit(self, event):
        if not self._manual:
            raise Unsupported(
                "With server_vad the server commits the buffer itself; set turn_detection to null."
            )
        x = np.concatenate(self._buffer) if self._buffer else np.zeros(0, np.float32)
        if len(x) < 1600:
            raise Unsupported(
                "The buffer holds less than 100 ms of audio.",
                code="input_audio_buffer_commit_empty",
            )
        self._buffer = []
        item = self._commit(_id("item"))
        self._waiting = {"samples": x, "item": item}

    def _do_conversation_item_create(self, event):
        item = event["item"]
        content, number = item.get("content") or [], item.get("id") or _id("item")
        kinds = {c.get("type") for c in content}
        if (item.get("type"), item.get("role")) != ("message", "user") or not (
            kinds and kinds <= {"input_text", "input_image"}
        ):
            raise Unsupported(
                "Only user messages with input_text or input_image.", "item"
            )
        images = [c["image_url"] for c in content if c["type"] == "input_image"]
        if len(images) > 1:
            raise Unsupported("One image at a time.", "item.content")
        for url in images:  # shown with the next question, spoken or written
            head, _, data = url.partition(";base64,")
            if head not in ("data:image/jpeg", "data:image/png"):
                raise Unsupported("Only JPEG or PNG as a data URL.", "item.content")
            self.session.a.model.load_vision()
            self.session.attach(base64.b64decode(data, validate=True))
            self._image = number
        texts = [c["text"] for c in content if c["type"] == "input_text"]
        if texts:
            texts = [self._waiting.get("text", ""), *texts]
            self._waiting = {"text": " ".join(filter(None, texts)), "item": number}
        self._add_item(self._message(number, "user", content))

    def _do_conversation_item_delete(self, event):
        if not self._image or event["item_id"] != self._image or not self.session.image:
            raise Unsupported("Only an image that was not asked about yet.", "item_id")
        self.session.attach(None)
        self._image = None
        self._event("conversation.item.deleted", item_id=event["item_id"])

    def _do_response_create(self, event):
        for key, value in (event.get("response") or {}).items():
            if value not in (None, [], self.config.get(key)):
                raise Unsupported(
                    f"'response.{key}' is not supported; use session.update.",
                    f"response.{key}",
                )
        if self._response:
            raise Unsupported(
                "A response is already in progress.",
                code="conversation_already_has_active_response",
            )
        if not self._waiting:
            raise Unsupported("There is no new user message to answer.")
        waiting, self._waiting = self._waiting, {}
        self._asked = waiting["item"]
        self._start_response()
        self.session.ask(waiting.get("text", ""), waiting.get("samples"))

    def _do_response_cancel(self, event):
        if not self._response:
            raise Unsupported(
                "There is no active response.", code="response_cancel_not_active"
            )
        self._finish("cancelled", "client_cancelled")
        self._asked, self._cancelling = None, True
        try:
            self.session.pause()
        finally:
            self._cancelling = False

    def _do_conversation_item_truncate(self, event):
        item, ms = event["item_id"], event["audio_end_ms"]
        if item not in self._items or event["content_index"] != 0:
            raise Unsupported("Only an answer of this session.", "item_id")
        turn, left, played = self._items[item]["turn"], ms / 1000, {}
        for name, it in self._items.items():  # earlier items were heard, later ones not
            if it["turn"] != turn:
                continue
            for part, seconds in it["parts"].items():
                played[part] = left if name == item else seconds
                left -= seconds if name == item else 0
            if name == item:
                break
        self.session.heard(turn, played)
        self._event(
            "conversation.item.truncated",
            item_id=item,
            content_index=0,
            audio_end_ms=ms,
        )

    # --- events of the session
    def _on(self, name: str, /, **d) -> None:
        with self._lock:
            handler = getattr(self, f"_on_{name}", None)
            if handler:
                handler(**d)

    def _ms(self) -> int:
        return round(1000 * self._received / RATE)

    def _on_listening(self):
        self._speech = _id("item")
        self._event(
            "input_audio_buffer.speech_started",
            audio_start_ms=max(0, self._ms() - 300),
            item_id=self._speech,
        )

    def _stop_speech(self):
        self._event(
            "input_audio_buffer.speech_stopped",
            audio_end_ms=self._ms(),
            item_id=self._speech,
        )

    def _forget_speech(self):
        """It was noise, or "dur": nothing is added to the conversation."""
        if self._speech:
            self._stop_speech()
            self._speech = None
            self._event("input_audio_buffer.cleared")

    def _on_discarded(self):
        self._forget_speech()

    def _on_not_speech(self):
        if self._asked:
            self._asked = None
            self._finish("failed")
        self._forget_speech()

    def _on_interrupted(self, turn):
        self._finish("cancelled", "turn_detected")

    def _on_stopped(self, turn):
        if self._cancelling:  # the client asked for it and knows
            return
        if not self._speech:  # a short "dur": the client must stop playing
            self._on_listening()
        self._finish("cancelled", "turn_detected")
        self._forget_speech()

    def _on_error(self, message):
        self._event(
            "error",
            error={"type": "server_error", "code": None, "message": message},
        )
        self._finish("failed")

    def _on_user(self, turn, text, image=False):
        if self._asked:
            item, self._asked = self._asked, None
        else:
            self._stop_speech()
            item, self._speech = self._commit(self._speech), None
        if self.config["audio"]["input"]["transcription"]:
            self._event(
                "conversation.item.input_audio_transcription.completed",
                item_id=item,
                content_index=0,
                transcript=text,
                usage={"type": "duration", "seconds": 0},
            )
        if not self._response:
            self._start_response()
        self._response["turn"] = turn

    def _on_say(self, turn, part, text, kind, source, times):
        r = self._mine(turn)
        if not r:
            return
        role = {"small_talk": "chat", "stall": "filler"}.get(source, source)
        if not r["place"] or r["role"] != role:
            self._close_item("completed")
            self._open_item(role)
        self._items[r["place"]["item_id"]]["parts"][part] = 0.0
        delta = f" {text}" if r["text"] else text
        r["text"] += delta
        name = "output_audio_transcript" if self.session.spoken else "output_text"
        self._event(f"response.{name}.delta", delta=delta, **r["place"])

    def _on_audio(self, turn, part, samples):
        r = self._mine(turn)
        if r:
            self._items[r["place"]["item_id"]]["parts"][part] += len(samples) / 48000
            x = np.clip(self._out(samples), -1, 1) * 32767
            raw = base64.b64encode(x.astype("<i2").tobytes()).decode()
            self._event("response.output_audio.delta", delta=raw, **r["place"])

    def _on_thought(self, turn, text, end):
        r = self._mine(turn)
        if not r or not self.config.get("seda", {}).get("reasoning"):
            return
        if text.startswith(r["thought"]):
            delta, r["thought"] = text[len(r["thought"]) :], text
            if delta:
                self._event("seda.reasoning.delta", response_id=r["id"], delta=delta)
        if end:
            self._event("seda.reasoning.done", response_id=r["id"], text=text)

    def _on_done(self, turn, times):
        if self._mine(turn):
            self._finish("completed")

    def _mine(self, turn) -> dict | None:
        r = self._response
        return r if r and r.get("turn") == turn else None

    # --- items and responses
    @staticmethod
    def _message(item: str, role: str, content: list, status="completed") -> dict:
        return {
            "id": item,
            "object": "realtime.item",
            "type": "message",
            "status": status,
            "role": role,
            "content": content,
        }

    def _add_item(self, item: dict) -> None:
        for step in ("added", "done"):
            self._event(
                f"conversation.item.{step}", previous_item_id=self._last_item, item=item
            )
        self._last_item = item["id"]

    def _commit(self, item: str) -> str:
        self._event(
            "input_audio_buffer.committed",
            previous_item_id=self._last_item,
            item_id=item,
        )
        content = [{"type": "input_audio", "transcript": None}]
        self._add_item(self._message(item, "user", content))
        return item

    def _response_object(self, status: str, reason: str | None = None, output=()):
        details = None
        if status in ("cancelled", "failed"):
            details = {"type": status, "reason": reason}
        return {
            "id": self._response["id"],
            "object": "realtime.response",
            "status": status,
            "status_details": details,
            "output": list(output),
            "output_modalities": self.config["output_modalities"],
            "usage": None,
        }

    def _start_response(self) -> None:
        self._out.reset()
        self._response = {
            "id": _id("resp"),
            "output": [],
            "role": None,
            "text": "",
            "thought": "",
            "place": None,  # of the item that is being said
        }
        self._event("response.created", response=self._response_object("in_progress"))

    def _open_item(self, role: str) -> None:
        """The Talker's sentence, a waiting sentence and the answer are items of their own in one response."""
        r, item = self._response, _id("item")
        index = len(r["output"])
        place = {
            "response_id": r["id"],
            "item_id": item,
            "output_index": index,
            "content_index": 0,
        }
        r.update(role=role, text="", place=place)
        self._items[item] = {"turn": r["turn"], "parts": {}}
        message = self._message(item, "assistant", [], "in_progress")
        message["seda_role"] = role
        self._event(
            "response.output_item.added",
            response_id=r["id"],
            output_index=index,
            item=message,
        )
        self._event(
            "conversation.item.added", previous_item_id=self._last_item, item=message
        )
        self._event("response.content_part.added", part=self._part(""), **place)

    def _part(self, text: str) -> dict:
        if self.session.spoken:
            return {"type": "audio", "transcript": text}
        return {"type": "text", "text": text}

    def _close_item(self, state: str) -> None:
        r = self._response
        if not r["place"]:
            return
        spoken, text, place = self.session.spoken, r["text"], r["place"]
        if spoken:
            self._event("response.output_audio.done", **place)
            self._event(
                "response.output_audio_transcript.done", transcript=text, **place
            )
        else:
            self._event("response.output_text.done", text=text, **place)
        self._event("response.content_part.done", part=self._part(text), **place)
        content = {"type": "output_audio", "transcript": text}
        if not spoken:
            content = {"type": "output_text", "text": text}
        item = self._message(place["item_id"], "assistant", [content], state)
        item["seda_role"] = r["role"]
        self._event(
            "response.output_item.done",
            response_id=r["id"],
            output_index=place["output_index"],
            item=item,
        )
        self._event(
            "conversation.item.done", previous_item_id=self._last_item, item=item
        )
        self._last_item, r["place"] = item["id"], None
        r["output"].append(item)

    def _finish(self, status: str, reason: str | None = None) -> None:
        r = self._response
        if not r:
            return
        self._close_item("completed" if status == "completed" else "incomplete")
        done = self._response_object(status, reason, r["output"])
        self._response = None
        self._event("response.done", response=done)
