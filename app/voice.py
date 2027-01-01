import asyncio
import json
import logging
import time
from collections import deque
from http.cookies import SimpleCookie
from uuid import uuid4

import socketio
import webrtcvad
from vosk import KaldiRecognizer, Model

from app import realtime
from app.auth.dependencies import get_current_user
from app.core.config import settings
from app.core.exceptions import AuthenticationError
from app.core.security import ACCESS_COOKIE as COOKIE
from app.core.security import decode_token
from app.db.session import AsyncSessionLocal
from app.hinglish import HinglishModel, HinglishStream, SpeechGate

logger = logging.getLogger(__name__)
RATE = 16000
FRAME_BYTES = 640
# Count captured frames, so network jitter cannot turn a short pause into a long one.
END_FRAMES = 45
MAX_TURN_FRAMES = 3000
sio = socketio.AsyncServer(
    async_mode="asgi",
    async_handlers=False,
    transports=["polling"],
    cors_allowed_origins=settings.CORS_ORIGINS,
    max_http_buffer_size=131072,
)
model = None
workers = asyncio.Semaphore(settings.VOICE_WORKERS)
sessions = {}


async def load_model():
    global model
    if settings.VOICE_MODEL_PATH:
        if settings.VOICE_ENGINE == "hinglish-swift":
            model = await asyncio.to_thread(HinglishModel, settings.VOICE_MODEL_PATH)
        else:
            model = await asyncio.to_thread(Model, model_path=settings.VOICE_MODEL_PATH)


class Capture:
    def __init__(self, capture_id, mode):
        self.capture_id = capture_id
        self.mode = mode
        self.bilingual = isinstance(model, HinglishModel)
        self.vad = (
            SpeechGate(settings.VOICE_VAD_PATH) if self.bilingual else webrtcvad.Vad(2)
        )
        self.pause_budget = 120
        self.before = deque(maxlen=20 if self.bilingual else 10)
        self.muted = False
        self.reset()

    def reset(self):
        self.recognizer = None
        self.turn = None
        self.quiet = self.frames = self.onset = 0
        self.segments = []
        self.last_caption = ""
        self.before.clear()
        self.pause_tail = deque(maxlen=18)

    def transcript(self, final):
        if isinstance(self.recognizer, HinglishStream):
            suffix = self.recognizer.transcript(final)
        else:
            tail = json.loads(
                self.recognizer.FinalResult()
                if final
                else self.recognizer.PartialResult()
            )
            suffix = tail.get("text" if final else "partial")
        text = " ".join(filter(None, [*self.segments, suffix]))
        return {"type": "transcript", "id": self.turn, "text": text, "final": final}

    def finish(self):
        if self.recognizer:
            result = self.transcript(True)
        elif self.mode == "dictation":
            result = {
                "type": "transcript",
                "id": self.capture_id,
                "text": "",
                "final": True,
            }
        else:
            return []
        self.reset()
        return [result]

    def endpoint_frames(self):
        if not self.bilingual:
            return END_FRAMES
        words = self.last_caption.lower().rstrip(".!? ,").split()
        if not words:
            return 150
        if words[-1] in {
            "and",
            "or",
            "but",
            "the",
            "my",
            "to",
            "if",
            "because",
            "aur",
            "ki",
            "agar",
            "mera",
            "meri",
            "mujhe",
            "umm",
            "uh",
        }:
            return 175
        question_words = {
            "where",
            "when",
            "who",
            "which",
            "what",
            "why",
            "how",
            "kahan",
            "kahaan",
            "kab",
            "kaise",
            "kya",
            "kaun",
            "kitna",
        }
        hindi_ending = words[-1] in {"hai", "hain", "karoon", "karun", "hoga", "hogi"}
        english_question = (
            self.last_caption.endswith("?") and words[0] in question_words
        )
        if len(words) >= 5 and (
            english_question or (hindi_ending and question_words.intersection(words))
        ):
            return 65
        return self.pause_budget

    def feed(self, data):
        events = []
        pending = bytearray()
        for offset in range(0, len(data), FRAME_BYTES):
            frame = data[offset : offset + FRAME_BYTES]
            speech = self.vad.is_speech(frame, RATE)
            if self.recognizer is None:
                self.before.append(frame)
                self.onset = self.onset + 1 if speech else 0
                if self.onset < 2:
                    continue
                self.recognizer = (
                    HinglishStream(model)
                    if isinstance(model, HinglishModel)
                    else KaldiRecognizer(model, RATE)
                )
                self.turn = self.capture_id if self.mode == "dictation" else uuid4().hex
                events.append({"type": "speech.start", "id": self.turn})
                pending.extend(b"".join(self.before))
                self.before.clear()
            else:
                if self.bilingual and speech and self.quiet >= 12:
                    self.pause_budget = min(
                        165, max(self.pause_budget, self.quiet + 20)
                    )
                if speech and self.pause_tail:
                    pending.extend(b"".join(self.pause_tail))
                    self.pause_tail.clear()
                if not self.bilingual or speech or self.quiet < 6:
                    pending.extend(frame)
                else:
                    self.pause_tail.append(frame)
            self.frames += 1
            self.quiet = 0 if speech else self.quiet + 1
            if self.bilingual and self.quiet == 18:
                if pending:
                    self.decode(bytes(pending))
                    pending.clear()
                # Decode the current suffix during the grace period so committing it is cheap.
                preview = self.transcript(True)
                self.recognizer.seal_phrase()
                preview["final"] = False
                if preview["text"] != self.last_caption:
                    self.last_caption = preview["text"]
                    events.append(preview)
            if (
                self.mode == "hands-free" and self.quiet >= self.endpoint_frames()
            ) or self.frames >= MAX_TURN_FRAMES:
                if pending:
                    self.decode(bytes(pending))
                    pending.clear()
                events.extend(self.finish())
                if self.mode == "dictation":
                    break
        if pending:
            self.decode(bytes(pending))
            event = self.transcript(False)
            if event["text"] != self.last_caption:
                self.last_caption = event["text"]
                events.append(event)
        return events

    def decode(self, audio):
        if isinstance(self.recognizer, HinglishStream):
            self.recognizer.feed(audio)
        elif self.recognizer.AcceptWaveform(audio):
            self.segments.append(json.loads(self.recognizer.Result()).get("text", ""))


async def publish(sid, events):
    for event in events:
        if (
            event["type"] == "transcript"
            and event["final"]
            and event["text"]
            and settings.VOICE_LOG_TRANSCRIPTS
        ):
            await asyncio.to_thread(
                logger.info, "Voice transcript [%s]: %r", event["id"], event["text"]
            )
        await sio.emit("assistant", {"v": 1, **event}, to=sid)


@sio.event
async def connect(sid, environ, auth):
    cookies = SimpleCookie()
    try:
        cookies.load(environ.get("HTTP_COOKIE", ""))
        token = auth.get("accessToken") if isinstance(auth, dict) else None
        if token is None:
            token = cookies[COOKIE].value
        if not isinstance(token, str) or len(token) > 4096:
            raise ValueError
        claims = decode_token(token, expected_type="access")
        async with AsyncSessionLocal() as db:
            user = await get_current_user(token, db)
        if not user.is_active:
            raise ValueError
    except (AuthenticationError, KeyError, ValueError):
        raise socketio.exceptions.ConnectionRefusedError("unauthenticated") from None
    if len(sessions) >= settings.VOICE_MAX_SESSIONS:
        raise socketio.exceptions.ConnectionRefusedError("Voice service is busy.")
    session = {
        "user_id": user.id,
        "expires": claims["exp"],
        "capture": None,
        "credit": 64000,
        "clock": time.monotonic(),
        "queue": asyncio.Queue(maxsize=40),
    }
    sessions[sid] = session
    session["worker"] = asyncio.create_task(process_capture(sid, session))


@sio.event
async def disconnect(sid, reason):
    session = sessions.pop(sid, None)
    if session and session["worker"] is not asyncio.current_task():
        session["worker"].cancel()
        await asyncio.gather(session["worker"], return_exceptions=True)
    if session:
        await realtime.stop(session)


async def authorized(sid):
    session = sessions.get(sid)
    if session and session["expires"] > time.time():
        return session
    await publish(
        sid,
        [
            {
                "type": "error",
                "code": "unauthenticated",
                "message": "Your session expired. Sign in again.",
            }
        ],
    )
    await sio.disconnect(sid)
    return None


async def enqueue(sid, kind, value):
    session = await authorized(sid)
    if not session:
        return
    try:
        session["queue"].put_nowait((kind, value))
    except asyncio.QueueFull:
        await publish(
            sid,
            [
                {
                    "type": "error",
                    "code": "voice_overloaded",
                    "message": "Speech processing fell behind. Start hands-free again.",
                }
            ],
        )
        await sio.disconnect(sid)


async def process_capture(sid, session):
    try:
        while True:
            kind, value = await session["queue"].get()
            if not await authorized(sid):
                return
            if kind == "audio":
                await recognize_audio(sid, session, value)
            else:
                await apply_control(sid, session, value)
    except Exception:
        logger.exception("Voice session processing failed")
        if sid in sessions:
            await publish(
                sid,
                [
                    {
                        "type": "error",
                        "code": "stt_failed",
                        "message": "Speech recognition failed. Try again.",
                    }
                ],
            )
            await sio.disconnect(sid)


@sio.on("audio")
async def audio(sid, data):
    if (
        not isinstance(data, bytes)
        or not 0 < len(data) <= 6400
        or len(data) % FRAME_BYTES
    ):
        return
    session = sessions.get(sid)
    if not session:
        return
    now = time.monotonic()
    session["credit"] = min(
        64000, session["credit"] + (now - session["clock"]) * 35200
    ) - len(data)
    session["clock"] = now
    if session["credit"] < 0:
        await publish(
            sid,
            [
                {
                    "type": "error",
                    "code": "audio_rate",
                    "message": "Audio arrived faster than the session could accept it.",
                }
            ],
        )
        await sio.disconnect(sid)
        return
    await enqueue(sid, "audio", data)


async def recognize_audio(sid, session, data):
    capture = session["capture"]
    if not capture or capture.muted:
        return
    async with workers:
        events = await asyncio.to_thread(capture.feed, data)
    if capture.mode == "dictation" and any(event.get("final") for event in events):
        session["capture"] = None
    await deliver(sid, session, events)


@sio.on("control")
async def control(sid, event):
    if isinstance(event, dict):
        await enqueue(sid, "control", event)


async def apply_control(sid, session, event):
    capture = session["capture"]
    kind, capture_id = event.get("type"), event.get("id")
    if not isinstance(capture_id, str) or not 0 < len(capture_id) <= 80:
        return
    if kind == "capture.start" and event.get("mode") in ("dictation", "hands-free"):
        if model is None:
            await publish(
                sid,
                [
                    {
                        "type": "error",
                        "id": capture_id,
                        "code": "speech_unavailable",
                        "message": "Speech is unavailable. You can type instead.",
                    }
                ],
            )
            return
        session["chat"] = event.get("chatId")
        session["capture"] = await asyncio.to_thread(Capture, capture_id, event["mode"])
    elif kind == "text":
        await realtime.submit(
            sid, session, event.get("chatId"), capture_id, event.get("text"), sio.emit
        )
    elif kind == "cancel" and session.get("last_key") == capture_id:
        await realtime.stop(session)
    elif capture and capture_id == capture.capture_id:
        if kind == "capture.end":
            session["capture"] = None
            async with workers:
                events = await asyncio.to_thread(capture.finish)
            await deliver(sid, session, events)
        elif kind == "capture.mute" and isinstance(event.get("muted"), bool):
            capture.muted = event["muted"]
            if capture.muted:
                async with workers:
                    events = await asyncio.to_thread(capture.finish)
                await deliver(sid, session, events)
        elif kind == "cancel":
            session["capture"] = None
            await publish(sid, [{"type": "cancelled", "id": capture_id}])


async def deliver(sid, session, events):
    for ev in events:
        if ev["type"] == "speech.start":
            await realtime.stop(session)
        await publish(sid, [ev])
        if (
            ev["type"] == "transcript"
            and ev["final"]
            and ev["text"].strip()
            and session.get("capture")
            and session["capture"].mode == "hands-free"
            and await authorized(sid)
        ):
            await realtime.submit(
                sid, session, session.get("chat"), ev["id"], ev["text"], sio.emit
            )
