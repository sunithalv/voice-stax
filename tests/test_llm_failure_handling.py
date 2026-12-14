"""Offline tests for permanent vs temporary LLM failures.

No network and no API credits: the Groq client is replaced by a fake that
raises the SDK's own error types.

Run:  python tests/test_llm_failure_handling.py   (pytest also works)
"""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]        # for standalone runs

import groq
import httpx

from test_tts_failure_handling import _FakeWebSocket, _provider as _tts_provider
from elevenlabs.core.api_error import ApiError

from voicestax.config.settings import VoiceSettings
from voicestax.core.audio_manager import AudioManager
from voicestax.core.chat_engine import ChatEngine
from voicestax.core.voice_agent import VoiceAgent
from voicestax.providers.llm.groq import GroqLLMProvider
from voicestax.session.voice_session import SessionData
from voicestax.utils.exceptions import LLMError, LLMPermanentError, LLMStreamingError


def _groq_error(cls, status, code):
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.invalid"))
    return cls("boom", response=response, body={"error": {"message": "m", "code": code}})


class _FailingCompletions:
    def __init__(self, error):
        self.error = error

    def create(self, **params):
        raise self.error


def _llm(error):
    provider = GroqLLMProvider(api_key="test-key", log_prefix="[test]")
    completions = _FailingCompletions(error)
    provider.client = type("C", (), {
        "chat": type("Ch", (), {"completions": completions})(),
        "models": type("M", (), {"list": lambda self: type("L", (), {"data": []})()})(),
    })()
    return provider


def _raised(error):
    try:
        _llm(error).stream_chat([{"role": "user", "content": "hi"}])
    except LLMError as exc:
        return exc
    raise AssertionError("expected an LLMError")


def test_permanent_errors():
    for cls, status, code, reason in (
        (groq.AuthenticationError, 401, "invalid_api_key", "invalid_api_key"),
        (groq.PermissionDeniedError, 403, None, "http_403"),
        (groq.NotFoundError, 404, "model_not_found", "model_not_found"),
        (groq.BadRequestError, 400, "model_decommissioned", "model_decommissioned"),
    ):
        exc = _raised(_groq_error(cls, status, code))
        assert isinstance(exc, LLMPermanentError) and exc.reason == reason, (status, exc)


def test_temporary_errors():
    for cls, status, code in (
        (groq.RateLimitError, 429, "rate_limit_exceeded"),
        (groq.InternalServerError, 503, None),
        (groq.BadRequestError, 400, "json_validate_failed"),
    ):
        exc = _raised(_groq_error(cls, status, code))
        assert type(exc) is LLMStreamingError, (status, exc)


def _run_turn(llm_error, tts_error=None):
    settings = VoiceSettings(stt_api_key="x", llm_api_key="x", tts_api_key="x")
    session = SessionData(settings)
    tts = _tts_provider(tts_error)
    session.tts_provider = tts
    session.stt_provider = object()
    session.llm_provider = _llm(llm_error)
    agent = VoiceAgent(session, AudioManager(tts_client=tts, stt_client=None),
                       ChatEngine(session.llm_provider))
    ws = _FakeWebSocket()

    async def run():
        session.set_state("listening")
        await agent.handle_user_message("What is computer vision?", ws)

    asyncio.run(run())
    return agent, session, ws


def test_permanent_llm_failure_apologises_and_ends_session():
    agent, session, ws = _run_turn(_groq_error(groq.NotFoundError, 404, "model_not_found"))
    types = [m["type"] for m in ws.sent]
    fatal = ws.sent[types.index("fatal_error")]
    assert fatal["capability"] == "llm" and fatal["reason"] == "model_not_found"
    spoken = [m["text"] for m in ws.sent if m["type"] == "transcript"]
    assert spoken == [session.settings.provider_failure_message], spoken
    assert types.index("fatal_error") < types.index("audio_chunk"), types
    assert types.count("fatal_error") == 1
    assert agent.session_ended
    assert session.conversation_history == []


def test_apology_falls_back_to_clip_when_tts_fails_too():
    quota = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded"}})
    agent, _, ws = _run_turn(_groq_error(groq.AuthenticationError, 401, "invalid_api_key"), quota)
    types = [m["type"] for m in ws.sent]
    assert "audio_chunk" in types and types.count("fatal_error") == 1, types
    assert agent.session_ended


def test_temporary_llm_failure_keeps_session():
    agent, _, ws = _run_turn(_groq_error(groq.InternalServerError, 503, None))
    assert not any(m["type"] == "fatal_error" for m in ws.sent), ws.sent
    assert any(m.get("text") == VoiceAgent.DEFAULT_ERROR_RESPONSE for m in ws.sent)
    assert not agent.session_ended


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
