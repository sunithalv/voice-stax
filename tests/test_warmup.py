"""Offline tests for provider warm-up: early permanent failures and tts_warmup.

Run:  python tests/test_warmup.py   (pytest also works)
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]        # for standalone runs

import groq
from elevenlabs.core.api_error import ApiError
from fastapi import FastAPI
from fastapi.testclient import TestClient

from test_llm_failure_handling import _groq_error, _llm
from test_stt_failure_handling import _FakeSTT
from test_tts_failure_handling import _provider as _tts, _raises

from voicestax.api import websocket_routes as routes
from voicestax.config.settings import VoiceSettings
from voicestax.providers.stt import assemblyai
from voicestax.utils.exceptions import (
    LLMPermanentError,
    STTPermanentError,
    TTSPermanentError,
)


def _quota():
    return ApiError(status_code=401, body={"detail": {"status": "quota_exceeded",
                                                      "message": "no credits"}})


def test_tts_warmup_raises_only_permanent_errors():
    exc = _raises(_tts(_quota()).warmup, TTSPermanentError)
    assert exc.reason == "quota_exceeded"
    _tts(ApiError(status_code=503, body={})).warmup()          # no exception
    _tts(ConnectionError("offline")).warmup()


def test_llm_warmup_raises_only_permanent_errors():
    error = _groq_error(groq.NotFoundError, 404, "model_not_found")
    assert _raises(_llm(error).warmup, LLMPermanentError).reason == "model_not_found"
    _llm(_groq_error(groq.InternalServerError, 503, None)).warmup()


def _press_start(tts, llm=None, stt=None, **options):
    """Connect, let the warm-up finish, press Start and collect messages."""
    async def no_validation(items):
        return None

    stt = stt or _FakeSTT([])
    originals = (routes.get_stt_provider, routes.get_tts_provider, routes.ensure_all_valid)
    routes.get_stt_provider = lambda **kw: stt
    routes.get_tts_provider = lambda **kw: tts
    routes.ensure_all_valid = no_validation
    try:
        app = FastAPI()
        settings = VoiceSettings(stt_api_key="x", llm_api_key="x", tts_api_key="x", **options)
        app.include_router(routes.create_router(settings, custom_llm_provider=llm or object()))
        seen = []
        with TestClient(app).websocket_connect("/ws/chat") as ws:
            time.sleep(0.5)
            ws.send_json({"type": "start"})
            while not seen or seen[-1]["type"] not in ("session_ended", "listening_ready"):
                seen.append(ws.receive_json())
        # system_ready opens every connection, clear_audio every spoken reply.
        return stt, [m["type"] for m in seen
                     if m["type"] not in ("system_ready", "clear_audio")]
    finally:
        routes.get_stt_provider, routes.get_tts_provider, routes.ensure_all_valid = originals


def test_quota_found_by_warmup_ends_at_start():
    stt, types = _press_start(_tts(_quota()))
    assert types[0] == "fatal_error" and "audio_chunk" in types, types     # the chime
    assert "greeting_started" not in types and stt.starts == 0, types


def test_bad_llm_model_found_by_warmup_apologises_at_start():
    llm = _llm(_groq_error(groq.NotFoundError, 404, "model_not_found"))
    stt, types = _press_start(_tts(), llm=llm)
    assert types[:2] == ["fatal_error", "transcript"] and "audio_chunk" in types, types
    assert types[-1] == "session_ended" and stt.starts == 0, types


def test_tts_warmup_can_be_switched_off():
    for enabled, expected in ((True, True), (False, False)):
        tts = _tts()
        spoken = []
        endpoint = tts.client.text_to_speech
        original = endpoint.convert
        endpoint.convert = lambda **p: spoken.append(p["text"]) or original(**p)
        stt, types = _press_start(tts, tts_warmup=enabled)
        assert types[-1] == "listening_ready", types
        assert ("Hi." in spoken) is expected, (enabled, spoken)


# --- STT ----------------------------------------------------------------------

class _FakeConnection:
    def __init__(self, reply):
        self.reply, self.sent = reply, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def recv(self, timeout=None):
        return json.dumps(self.reply)

    def send(self, data):
        self.sent.append(json.loads(data))


def _stt_warmup(reply):
    connection = _FakeConnection(reply)
    original = assemblyai.sync_connect
    assemblyai.sync_connect = lambda *a, **kw: connection
    try:
        assemblyai.AssemblyAISTTProvider(api_key="k", log_prefix="[test]").warmup()
    finally:
        assemblyai.sync_connect = original
    return connection


def test_stt_warmup():
    assert _stt_warmup({"type": "Begin"}).sent == [{"type": "Terminate"}]
    _stt_warmup({"type": "Error", "error_code": 3005, "error": "Session Cancelled"})
    exc = _raises(lambda: _stt_warmup(
        {"type": "Error", "error_code": 1008,
         "error": "Unauthorized Connection: Insufficient funds"}), STTPermanentError)
    assert exc.reason == "insufficient_funds"


class _BadSTT(_FakeSTT):
    def warmup(self):
        raise STTPermanentError("invalid_settings")


def test_bad_stt_found_by_warmup_skips_greeting():
    stt = _BadSTT([])
    _, types = _press_start(_tts(), stt=stt)
    assert types[0] == "fatal_error" and "greeting_started" not in types, types
    assert types[-1] == "session_ended" and stt.starts == 0, types


def test_bad_llm_and_stt_report_llm_without_greeting():
    llm = _llm(_groq_error(groq.NotFoundError, 404, "model_not_found"))
    for tts in (_tts(), _tts(_quota())):
        _, types = _press_start(tts, llm=llm, stt=_BadSTT([]))
        assert types.count("fatal_error") == 1 and "greeting_started" not in types, types
        assert "audio_chunk" in types and types[-1] == "session_ended", types


def test_stt_failure_cuts_the_greeting_short():
    ten_seconds = (b"\x00\x00" * 24000 * 10,)
    tts = _tts()
    tts.client.text_to_speech.chunks = ten_seconds
    stt = _FakeSTT([(0.3, STTPermanentError("insufficient_funds"))])
    original = tts.client.text_to_speech.convert
    # Only the greeting is long; the apology after it is short.
    def convert(**params):
        if not params["text"].startswith("Hello"):
            tts.client.text_to_speech.chunks = (b"\x00\x00" * 480,)
        return original(**params)
    tts.client.text_to_speech.convert = convert
    started = time.perf_counter()
    _, types = _press_start(tts, stt=stt, tts_warmup=False)
    assert time.perf_counter() - started < 6, "greeting was not cut short"
    assert "greeting_done" not in types and types[-1] == "session_ended", types


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
