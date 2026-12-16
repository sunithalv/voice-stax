"""Offline tests for permanent vs temporary STT failures.

No network and no API credits: AssemblyAI is classified from the messages it
documents, and the real WebSocket route runs with fake STT and TTS providers.

Run:  python tests/test_stt_failure_handling.py   (pytest also works)
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]        # for standalone runs

from elevenlabs.core.api_error import ApiError
from fastapi import FastAPI
from fastapi.testclient import TestClient

from test_tts_failure_handling import _provider as _tts_provider

from voicestax.api import websocket_routes as routes
from voicestax.config.settings import VoiceSettings
from voicestax.providers.stt.assemblyai import AssemblyAISTTProvider
from voicestax.utils.exceptions import STTConnectionError, STTError, STTPermanentError


# --- classification of what AssemblyAI sends ---------------------------------

def _errors_for(message: dict):
    provider = AssemblyAISTTProvider(api_key="test-key", log_prefix="[test]")
    seen = []
    asyncio.run(provider._handle_message(message, lambda *a: None, seen.append))
    return seen


def test_account_and_key_errors_are_permanent():
    for text, reason in (
        ("Unauthorized Connection: Invalid API key", "invalid_api_key"),
        ("Unauthorized Connection: API key is disabled", "api_key_disabled"),
        ("Unauthorized Connection: Insufficient funds", "insufficient_funds"),
        ("Unauthorized Connection: No metronome account found", "unauthorized"),
    ):
        [exc] = _errors_for({"type": "Error", "error_code": 1008, "error": text})
        assert isinstance(exc, STTPermanentError) and exc.reason == reason, (text, exc)


def test_rejected_setting_is_permanent():
    # Error text AssemblyAI sent for an unknown speech_model (live test, 14 Dec);
    # the code was not logged then, and classification does not depend on it.
    text = "User Input Validation Error: Invalid 'speech_model': Input should be 'u3-rt-pro'"
    [exc] = _errors_for({"type": "Error", "error_code": 3006, "error": text})
    assert isinstance(exc, STTPermanentError) and exc.reason == "invalid_settings", exc


def test_other_stream_errors_are_temporary():
    for code, text in (
        (1008, "Unauthorized Connection: Too many concurrent sessions"),
        (3005, "Session Cancelled: An error occurred"),
        (3008, "Session Expired: Maximum session duration exceeded"),
        (1011, "Error authenticating connection"),
    ):
        [exc] = _errors_for({"type": "Error", "error_code": code, "error": text})
        assert type(exc) is STTError, (code, exc)


# --- the WebSocket route ------------------------------------------------------

class _FakeSTT:
    """Each start_streaming() takes the next (delay_s, error) from the script."""

    def __init__(self, script, ready=True):
        self.script = list(script)
        self.ready = ready
        self.starts = 0
        self.is_ready = False
        self.is_muted = False
        self.last_partial = ""
        self._stream_task = None

    def start_streaming(self, on_transcript, on_error):
        self.starts += 1
        self.is_ready = self.ready
        if self.script:
            delay, error = self.script.pop(0)

            def fail():
                self.is_ready = False
                on_error(error)

            asyncio.get_running_loop().call_later(delay, fail)

    def stop_streaming(self):
        self.is_ready = False

    async def stop_streaming_and_wait(self):
        self.stop_streaming()

    async def send_audio(self, chunk):
        pass

    async def force_end_turn(self):
        return True


def _run(stt, until, tts_error=None, presses=1):
    """Press Start and collect server messages until a message of type `until`."""
    async def no_validation(items):
        return None

    originals = (routes.get_stt_provider, routes.get_tts_provider, routes.ensure_all_valid)
    routes.get_stt_provider = lambda **kw: stt
    routes.get_tts_provider = lambda **kw: _tts_provider(tts_error)
    routes.ensure_all_valid = no_validation
    try:
        app = FastAPI()
        settings = VoiceSettings(stt_api_key="x", llm_api_key="x", tts_api_key="x",
                                 tts_warmup=False)
        app.include_router(routes.create_router(settings, custom_llm_provider=object()))
        seen = []
        with TestClient(app).websocket_connect("/ws/chat") as ws:
            for _ in range(presses):
                ws.send_json({"type": "start"})
                seen.append(ws.receive_json())
                while seen[-1]["type"] != until:
                    seen.append(ws.receive_json())
        return settings, seen
    finally:
        routes.get_stt_provider, routes.get_tts_provider, routes.ensure_all_valid = originals


def _check_apology_and_end(settings, seen, reason):
    types = [m["type"] for m in seen]
    assert types.count("fatal_error") == 1, types
    fatal = seen[types.index("fatal_error")]
    assert fatal["capability"] == "stt" and fatal["reason"] == reason, fatal
    after = seen[types.index("fatal_error"):]
    assert any(m.get("text") == settings.provider_failure_message for m in after), types
    assert any(m["type"] == "audio_chunk" for m in after), types
    assert types[-1] == "session_ended", types


def test_bad_key_reported_during_greeting():
    stt = _FakeSTT([(0, STTPermanentError("invalid_api_key"))])
    settings, seen = _run(stt, "session_ended")
    _check_apology_and_end(settings, seen, "invalid_api_key")
    assert "listening_ready" not in [m["type"] for m in seen]


def test_funds_run_out_while_listening():
    stt = _FakeSTT([(1.0, STTPermanentError("insufficient_funds"))])
    settings, seen = _run(stt, "session_ended")
    _check_apology_and_end(settings, seen, "insufficient_funds")
    assert "listening_ready" in [m["type"] for m in seen]


def test_dropped_stream_reconnects_then_gives_up():
    drop = STTConnectionError("connection closed")
    stt = _FakeSTT([(1.0, drop), (0.3, drop), (0.3, drop)])
    settings, seen = _run(stt, "session_ended")
    _check_apology_and_end(settings, seen, "repeated_failures")
    assert stt.starts == 3, stt.starts          # the first start and two reconnects


def test_start_still_works_when_tts_and_stt_both_fail():
    quota = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded"}})
    failure = (0, STTPermanentError("invalid_settings"))
    stt = _FakeSTT([failure, failure])
    _, seen = _run(stt, "session_ended", tts_error=quota, presses=2)
    assert [m["type"] for m in seen].count("session_ended") == 2


def test_temporary_failure_at_start_can_be_retried():
    stt = _FakeSTT([(0, STTError("server error"))], ready=False)
    _, seen = _run(stt, "provider_error")
    assert not any(m["type"] == "fatal_error" for m in seen)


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
