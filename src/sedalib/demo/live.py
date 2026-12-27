"""seda-live as a Gradio app: the page of the browser version, with the models on the server.

    python -m sedalib.demo.live

``SEDA_LIVE_NATIVE`` is the folder of the engine libraries; ``SEDA_LIVE_MODEL`` a local model folder (default: the Hub).
The microphone is sent to this server and is not stored. OpenAI's libraries can connect to ``/v1/realtime``.
"""

import asyncio
import base64
import json
import os
from pathlib import Path

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from gradio import Server

from sedalib.live.realtime import RealtimeConnection
from sedalib.live.session import LiveAssistant, LiveSession

PAGE = Path(__file__).parent / "live_page"


def build(assistant: LiveAssistant) -> Server:
    server = Server()
    server.mount("/ui", StaticFiles(directory=PAGE))

    @server.get("/")
    def page():
        return FileResponse(PAGE / "index.html")

    @server.api(name="reply")
    def reply(text: str) -> str:
        """Answer one question by text, without history."""
        return " ".join(
            e.text for e in assistant.model.reply(text) if e.kind == "answer"
        )

    @server.websocket("/live")
    async def live(socket: WebSocket):
        await socket.accept()
        loop, out = asyncio.get_running_loop(), asyncio.Queue()

        def emit(event, /, **d):
            if event == "audio":
                head = np.array([d["turn"], d["part"]], np.uint32).tobytes()
                pcm = np.clip(d["samples"], -1, 1) * 32767
                item = head + pcm.astype(np.int16).tobytes()
            else:
                item = json.dumps({"type": event, **d}, ensure_ascii=False)
            loop.call_soon_threadsafe(out.put_nowait, item)

        async def send():
            while True:
                item = await out.get()
                if isinstance(item, bytes):
                    await socket.send_bytes(item)
                else:
                    await socket.send_text(item)

        session = await asyncio.to_thread(LiveSession, assistant, emit)
        sender = asyncio.create_task(send())

        def see(d):
            try:
                if d["op"] == "vision":
                    assistant.model.load_vision()
                else:
                    data = d.get("data")
                    session.attach(data and base64.b64decode(data))
                    if not data:
                        return
                emit(d["op"], ok=True)
            except Exception as e:
                emit(d["op"], ok=False, message=str(e))

        emit("ready")
        try:
            while True:
                m = await socket.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes"):
                    x = np.frombuffer(m["bytes"], np.int16).astype(np.float32) / 32768
                    await asyncio.to_thread(session.push, x)
                    continue
                d = json.loads(m["text"])
                if d["op"] == "silence":
                    session.detector.silence = min(3000, max(200, int(d["ms"])))
                elif d["op"] == "heard":
                    parts = {int(k): float(v) for k, v in d["parts"].items()}
                    session.heard(int(d["turn"]), parts)
                elif d["op"] in ("vision", "image"):
                    # not awaited: the microphone goes on meanwhile
                    asyncio.create_task(asyncio.to_thread(see, d))
                elif d["op"] in ("mute", "stop", "pause", "new"):
                    call = session.new_chat if d["op"] == "new" else None
                    await asyncio.to_thread(call or getattr(session, d["op"]))
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            await asyncio.to_thread(session.close)

    @server.websocket("/v1/realtime")
    async def realtime(socket: WebSocket):
        await socket.accept(
            subprotocol="realtime"
            if "realtime" in socket.scope.get("subprotocols", [])
            else None
        )
        loop, out = asyncio.get_running_loop(), asyncio.Queue()

        def send(event):
            loop.call_soon_threadsafe(out.put_nowait, event)

        async def forward():
            while True:
                await socket.send_json(await out.get())

        connection = await asyncio.to_thread(RealtimeConnection, assistant, send)
        sender = asyncio.create_task(forward())
        try:
            while True:
                event = await socket.receive_json()
                await asyncio.to_thread(connection.handle, event)
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            await asyncio.to_thread(connection.close)

    return server


def main() -> None:
    native = os.environ["SEDA_LIVE_NATIVE"]
    local = os.environ.get("SEDA_LIVE_MODEL")
    assistant = (
        LiveAssistant(local, native)
        if local
        else LiveAssistant.from_pretrained(native=native)
    )
    build(assistant).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )


if __name__ == "__main__":
    main()
