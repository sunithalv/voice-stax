"""Offline tests: 3 temporary LLM or TTS failures in a row end the session.

Run:  python tests/test_repeated_failures.py   (pytest also works)
"""

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]        # for standalone runs

import groq
from elevenlabs.core.api_error import ApiError

from test_llm_failure_handling import _groq_error, _llm
from test_tts_failure_handling import _FakeWebSocket, _provider as _tts

from voicestax.config.settings import VoiceSettings
from voicestax.core.audio_manager import AudioManager
from voicestax.core.chat_engine import ChatEngine
from voicestax.core.voice_agent import VoiceAgent
from voicestax.session.voice_session import SessionData


def _down():
    return _groq_error(groq.InternalServerError, 503, None)


class _ScriptedLLM:
    """stream_chat() takes the next step: "ok", "slow" or an exception."""

    def __init__(self, *steps):
        self.steps = list(steps)

    def stream_chat(self, messages):
        step = self.steps.pop(0)
        if step == "slow":
            time.sleep(0.4)
            return iter(())
        if step != "ok":
            return _llm(step).stream_chat(messages)
        delta = type("D", (), {"content": '{"intent":"conversation","response":"Sure thing."}'})()
        choice = type("C", (), {"delta": delta})()
        return iter([type("K", (), {"choices": [choice]})()])


def _agent(llm, tts, **options):
    session = SessionData(VoiceSettings(stt_api_key="x", llm_api_key="x",
                                        tts_api_key="x", **options))
    session.tts_provider, session.stt_provider, session.llm_provider = tts, object(), llm
    agent = VoiceAgent(session, AudioManager(tts_client=tts, stt_client=None), ChatEngine(llm))
    return agent, session


def _turns(agent, session, count, before_turn=None):
    """Run user turns; return the messages sent during each one."""
    async def run():
        session.set_state("listening")
        sent = []
        for i in range(count):
            if before_turn:
                before_turn(i)
            ws = _FakeWebSocket()
            await agent.handle_user_message(f"Question {i}?", ws)
            sent.append(ws.sent)
        return sent

    return asyncio.run(run())


def _fatal(messages):
    return [m for m in messages if m["type"] == "fatal_error"]


def test_third_llm_failure_in_a_row_apologises():
    agent, session = _agent(_ScriptedLLM(_down(), _down(), _down()), _tts())
    first, second, third = _turns(agent, session, 3)
    for turn in (first, second):
        assert not _fatal(turn)
        assert any(m.get("text") == VoiceAgent.DEFAULT_ERROR_RESPONSE for m in turn)
    [fatal] = _fatal(third)
    assert fatal["capability"] == "llm" and fatal["reason"] == "repeated_failures"
    assert any(m.get("text") == session.settings.provider_failure_message for m in third)
    assert agent.session_ended


def test_a_good_reply_resets_the_llm_count():
    agent, session = _agent(_ScriptedLLM(_down(), _down(), "ok", _down(), _down()), _tts())
    assert not any(_fatal(turn) for turn in _turns(agent, session, 5))
    assert not agent.session_ended


def test_llm_timeouts_count_as_failures():
    agent, session = _agent(_ScriptedLLM("slow", "slow", "slow"), _tts(),
                            llm_timeout_seconds=0)
    turns = _turns(agent, session, 3)
    assert _fatal(turns[2]) and not _fatal(turns[1]), turns[2]
    assert agent.session_ended


def _tts_that(plan):
    """A TTS provider whose turns succeed or fail as listed in `plan`."""
    tts = _tts()
    down = ApiError(status_code=503, body={"detail": {"status": "service_unavailable"}})

    def before_turn(i):
        tts.client.text_to_speech.error = None if plan[i] else down

    return tts, before_turn


def test_third_tts_failure_in_a_row_plays_the_clip():
    tts, plan = _tts_that([False, False, False])
    agent, session = _agent(_ScriptedLLM("ok", "ok", "ok"), tts)
    first, second, third = _turns(agent, session, 3, plan)
    for turn in (first, second):
        assert any(m["type"] == "tts_error" for m in turn) and not _fatal(turn)
    [fatal] = _fatal(third)
    assert fatal["capability"] == "tts" and fatal["reason"] == "repeated_failures"
    assert any(m["type"] == "audio_chunk" for m in third)          # the chime
    assert agent.session_ended


def test_spoken_reply_resets_the_tts_count():
    tts, plan = _tts_that([False, False, True, False, False])
    agent, session = _agent(_ScriptedLLM(*["ok"] * 5), tts)
    assert not any(_fatal(turn) for turn in _turns(agent, session, 5, plan))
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
