"""Offline tests for permanent vs temporary TTS failures.

No network and no API credits: the ElevenLabs client is replaced by a fake
that raises the SDK's ApiError the way the real one does.

Run:  python tests/test_tts_failure_handling.py   (pytest also works)
"""

import asyncio
import base64
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, for standalone runs

from elevenlabs.core.api_error import ApiError

from voicestax.config.settings import VoiceSettings
from voicestax.core.audio_manager import AudioManager
from voicestax.core.voice_agent import VoiceAgent
from voicestax.providers.tts.elevenlabs import ElevenLabsTTSProvider
from voicestax.session.voice_session import SessionData
from voicestax.utils.fallback_audio import load_pcm_clip
from voicestax.utils.exceptions import (
    ProviderPermanentError,
    TTSError,
    TTSPermanentError,
    TTSStreamingError,
)


class _FakeTTSEndpoint:
    def __init__(self, error=None, chunks=(b"\x00\x00" * 480,)):
        self.error = error
        self.chunks = chunks

    def convert(self, **params):
        if self.error is not None:
            raise self.error
        yield from self.chunks


class _FakeClient:
    def __init__(self, **kw):
        self.text_to_speech = _FakeTTSEndpoint(**kw)


class _FakeWebSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, data):
        self.sent.append(data)


def _provider(error=None):
    p = ElevenLabsTTSProvider(api_key="test-key", log_prefix="[test]")
    p.client = _FakeClient(error=error)
    return p


def _drain(provider):
    return list(provider.stream_tts("Hello there."))


def _raises(fn, exc_type):
    try:
        fn()
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# --- provider classification -------------------------------------------------

def test_quota_exceeded_is_permanent():
    err = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded",
                                                     "message": "You exceeded your quota"}})
    exc = _raises(lambda: _drain(_provider(err)), TTSPermanentError)
    assert exc.capability == "tts" and exc.reason == "quota_exceeded"
    # Still caught by existing `except TTSError` handlers.
    assert isinstance(exc, TTSError) and isinstance(exc, ProviderPermanentError)


def test_unknown_voice_is_permanent():
    err = ApiError(status_code=404, body={"detail": {"status": "voice_not_found",
                                                     "message": "Voice not found"}})
    exc = _raises(lambda: _drain(_provider(err)), TTSPermanentError)
    assert exc.reason == "voice_not_found"


def test_invalid_voice_id_400_is_permanent():
    # What ElevenLabs really returns for an unknown voice_id (seen live, 11 Dec).
    err = ApiError(status_code=400, body={"detail": {
        "status": "invalid_uid",
        "message": "An invalid ID has been received: 'nonexistent-voice-id'."}})
    exc = _raises(lambda: _drain(_provider(err)), TTSPermanentError)
    assert exc.reason == "invalid_uid"


def test_other_400_is_temporary():
    # A 400 that depends on one turn's text must not end the session.
    err = ApiError(status_code=400, body={"detail": {"status": "max_character_limit_exceeded"}})
    exc = _raises(lambda: _drain(_provider(err)), TTSStreamingError)
    assert not isinstance(exc, ProviderPermanentError)


def test_permanent_status_without_json_body_uses_http_code():
    err = ApiError(status_code=401, body="Unauthorized")
    exc = _raises(lambda: _drain(_provider(err)), TTSPermanentError)
    assert exc.reason == "http_401"


def test_rate_limit_and_server_errors_are_temporary():
    for code in (429, 500, 503):
        err = ApiError(status_code=code, body={"detail": {"status": "too_many_requests"}})
        exc = _raises(lambda: _drain(_provider(err)), TTSStreamingError)
        assert not isinstance(exc, ProviderPermanentError), code


def test_success_yields_audio():
    assert _drain(_provider()) == [b"\x00\x00" * 480]


# --- audio manager and agent -------------------------------------------------

def _session_and_audio(error):
    settings = VoiceSettings(stt_api_key="x", llm_api_key="x", tts_api_key="x")
    session = SessionData(settings)
    provider = _provider(error)
    session.tts_provider = provider
    session.stt_provider = object()
    session.llm_provider = object()
    return session, AudioManager(tts_client=provider, stt_client=None)


def test_audio_manager_keeps_permanent_error_type():
    err = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded"}})
    session, audio = _session_and_audio(err)

    async def run():
        await audio.stream_text(_FakeWebSocket(), "Hello there.", session)

    exc = _raises(lambda: asyncio.run(run()), TTSPermanentError)
    assert exc.reason == "quota_exceeded"


def test_agent_reports_fatal_error_and_ends_session():
    err = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded"}})
    session, audio = _session_and_audio(err)
    agent = VoiceAgent(session, audio, chat_engine=None)
    ws = _FakeWebSocket()

    asyncio.run(agent._stream_and_track(websocket=ws, text="Hello there."))

    fatal = [m for m in ws.sent if m.get("type") == "fatal_error"]
    assert len(fatal) == 1, ws.sent
    assert fatal[0]["capability"] == "tts" and fatal[0]["reason"] == "quota_exceeded"
    assert "quota exceeded" in fatal[0]["message"]
    assert not any(m.get("type") == "tts_error" for m in ws.sent)
    assert agent.session_ended

    # The bundled failure clip is played after fatal_error (not via TTS).
    types = [m.get("type") for m in ws.sent]
    first_chunk = types.index("audio_chunk")
    assert types.index("fatal_error") < first_chunk, types
    assert types[-1] == "complete", types
    clip = b"".join(base64.b64decode(m["audio"]) for m in ws.sent if m["type"] == "audio_chunk")
    assert len(clip) > 24000, len(clip)          # > 0.5 s of 24 kHz PCM16


# --- failure clip --------------------------------------------------------------

def _write_wav(path, rate, seconds=0.5, channels=1):
    n = int(rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"\x10\x00" * n * channels)


def test_clip_is_resampled_to_tts_rate():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "clip_16k.wav"
        _write_wav(path, 16000, seconds=0.5)
        pcm = load_pcm_clip(str(path), 24000)
    assert len(pcm) == 12000 * 2, len(pcm)       # 0.5 s at 24 kHz = 12000 samples x 2 bytes


def test_bad_clip_falls_back_to_text_only():
    err = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded"}})
    session, audio = _session_and_audio(err)
    with tempfile.TemporaryDirectory() as d:
        stereo = Path(d) / "stereo.wav"
        _write_wav(stereo, 24000, channels=2)
        for path in (str(Path(d) / "missing.wav"), str(stereo)):
            session.settings.tts_failure_audio = path
            agent = VoiceAgent(session, audio, chat_engine=None)
            ws = _FakeWebSocket()
            asyncio.run(agent._stream_and_track(websocket=ws, text="Hello there."))
            assert any(m.get("type") == "fatal_error" for m in ws.sent), path
            assert not any(m.get("type") == "audio_chunk" for m in ws.sent), path
            assert agent.session_ended, path


def test_non_pcm_output_skips_clip():
    err = ApiError(status_code=401, body={"detail": {"status": "quota_exceeded"}})
    session, audio = _session_and_audio(err)
    audio.tts_client.output_format = "mp3_44100_128"
    agent = VoiceAgent(session, audio, chat_engine=None)
    ws = _FakeWebSocket()
    asyncio.run(agent._stream_and_track(websocket=ws, text="Hello there."))
    assert any(m.get("type") == "fatal_error" for m in ws.sent)
    assert not any(m.get("type") == "audio_chunk" for m in ws.sent)
    assert agent.session_ended


def test_agent_temporary_error_keeps_session():
    err = ApiError(status_code=503, body={"detail": {"status": "service_unavailable"}})
    session, audio = _session_and_audio(err)
    agent = VoiceAgent(session, audio, chat_engine=None)
    ws = _FakeWebSocket()

    asyncio.run(agent._stream_and_track(websocket=ws, text="Hello there."))

    assert any(m.get("type") == "tts_error" for m in ws.sent), ws.sent
    assert not any(m.get("type") == "fatal_error" for m in ws.sent)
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
