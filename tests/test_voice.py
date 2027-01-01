import asyncio
import base64
import json
import threading

import pytest
from httpx import ASGITransport, AsyncClient

from app import voice
from app.main import app


def test_pause_then_resume_produces_one_final_turn(monkeypatch):
    spoken = bytes([1]) * voice.FRAME_BYTES
    quiet = bytes(voice.FRAME_BYTES)

    class Vad:
        def is_speech(self, frame, rate):
            return frame == spoken

    class Recognizer:
        def __init__(self, model, rate):
            self.words = []

        def AcceptWaveform(self, data):
            if spoken in data:
                self.words.append("speech")
            return False

        def PartialResult(self):
            return json.dumps({"partial": " ".join(self.words)})

        def FinalResult(self):
            return json.dumps({"text": " ".join(self.words)})

    monkeypatch.setattr(voice, "KaldiRecognizer", Recognizer)
    capture = voice.Capture("capture", "hands-free")
    capture.vad = Vad()
    start, partial = capture.feed(spoken * 3)
    assert start["type"] == "speech.start"
    assert not partial["final"]
    assert capture.feed(quiet * 40) == []
    (resumed,) = capture.feed(spoken * 3)
    assert resumed["id"] == start["id"]
    assert capture.feed(quiet * 44) == []
    (final,) = capture.feed(quiet)
    assert final["final"] and final["id"] == start["id"]
    assert final["text"] == "speech speech"
    assert capture.feed(quiet * 50) == []


@pytest.mark.asyncio
async def test_socket_io_rejects_guest_over_polling():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        params = {"EIO": "4", "transport": "polling"}
        opened = await client.get("/socket.io/", params=params)
        assert opened.status_code == 200
        params["sid"] = json.loads(opened.text[1:])["sid"]
        try:
            connected = await client.post("/socket.io/", params=params, content="40")
            assert connected.status_code == 200
            rejected = await client.get("/socket.io/", params=params)
            assert json.loads(rejected.text[2:])["message"] == "unauthenticated"
        finally:
            await client.post("/socket.io/", params=params, content="1")


@pytest.mark.asyncio
async def test_socket_io_accepts_an_active_user_cookie(monkeypatch):
    from types import SimpleNamespace

    from app.core.security import create_access_token

    async def active_user(token, db):
        return SimpleNamespace(id=1, is_active=True)

    monkeypatch.setattr(voice, "get_current_user", active_user)
    monkeypatch.setattr(voice, "model", object())
    token, _ = create_access_token(1)
    entered = threading.Event()
    release = threading.Event()
    received = []

    def slow_inference(self, data):
        received.append(data)
        entered.set()
        release.wait(timeout=5)
        return []

    monkeypatch.setattr(voice.Capture, "feed", slow_inference)
    headers = {"Cookie": f"{voice.COOKIE}={token}"}
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://localhost", headers=headers
    ) as client:
        params = {"EIO": "4", "transport": "polling"}
        opened = await client.get("/socket.io/", params=params)
        params["sid"] = json.loads(opened.text[1:])["sid"]
        try:
            await client.post("/socket.io/", params=params, content="40")
            accepted = await client.get("/socket.io/", params=params)
            assert accepted.text.startswith("40")
            json.loads(accepted.text[2:])["sid"]
            await client.post(
                "/socket.io/",
                params=params,
                content='42["control",{"type":"capture.start","id":"test","mode":"dictation"}]',
            )
            first = bytes(640)
            second = bytes([1]) * 640

            async def post_audio(pcm):
                attachment = base64.b64encode(pcm).decode()
                packet = '451-["audio",{"_placeholder":true,"num":0}]\x1eb' + attachment
                return await client.post("/socket.io/", params=params, content=packet)

            first_post = asyncio.create_task(post_audio(first))
            assert await asyncio.to_thread(entered.wait, 2)
            try:
                assert (await asyncio.wait_for(first_post, 1)).status_code == 200
                assert (
                    await asyncio.wait_for(post_audio(second), 1)
                ).status_code == 200
                assert received == [first]
            finally:
                release.set()

            async with asyncio.timeout(2):
                while len(received) < 2:
                    await asyncio.sleep(0.01)
            assert received == [first, second]
        finally:
            release.set()
            await client.post("/socket.io/", params=params, content="1")


def test_hinglish_partials_are_replaced_and_finalized():
    from app.hinglish import PARTIAL_INTERVAL, WINDOW_BYTES, HinglishStream

    class Model:
        def decode(self, pcm):
            return f"decoded {len(pcm)}"

    stream = HinglishStream(Model())
    stream.feed(bytes(PARTIAL_INTERVAL - 640))
    assert stream.transcript(False) == ""
    stream.feed(bytes(640))
    assert stream.transcript(False) == f"decoded {PARTIAL_INTERVAL}"
    stream.feed(bytes(WINDOW_BYTES - PARTIAL_INTERVAL + 640))
    assert stream.transcript(True) == f"decoded {WINDOW_BYTES} decoded 640"


@pytest.mark.asyncio
async def test_capture_delivery_permissions(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    session = {"capture": SimpleNamespace(mode="dictation"), "chat": "original"}
    publish = AsyncMock()
    submit = AsyncMock()
    monkeypatch.setattr(voice, "publish", publish)
    monkeypatch.setattr(voice, "authorized", AsyncMock(return_value=session))
    monkeypatch.setattr(voice.realtime, "submit", submit)
    await voice.deliver(
        "sid",
        session,
        [
            {
                "type": "transcript",
                "text": "please edit",
                "id": "dictation",
                "final": True,
            }
        ],
    )
    assert not submit.called
    session["capture"].mode = "hands-free"
    await voice.deliver(
        "sid",
        session,
        [
            {"type": "transcript", "text": "not yet", "id": "spoken", "final": False},
            {
                "type": "transcript",
                "text": "final question",
                "id": "spoken",
                "final": True,
            },
        ],
    )
    submit.assert_awaited_once_with(
        "sid", session, "original", "spoken", "final question", voice.sio.emit
    )
    assert publish.await_count == 3


@pytest.mark.asyncio
async def test_text_does_not_need_speech(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(voice, "model", None)
    submit = AsyncMock()
    monkeypatch.setattr(voice.realtime, "submit", submit)
    session = {"capture": None}
    await voice.apply_control(
        "sid", session, {"type": "text", "id": "x", "chatId": "test", "text": "ask"}
    )
    submit.assert_awaited_once_with("sid", session, "test", "x", "ask", voice.sio.emit)
