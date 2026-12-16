"""Offline tests for the idle watchdog clock.

Run:  python tests/test_idle_clock.py   (pytest also works)
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_stt_failure_handling import _FakeSTT, _run
from voicestax.config.settings import VoiceSettings
from voicestax.session.voice_session import SessionData


def _session():
    return SessionData(VoiceSettings(stt_api_key="x", llm_api_key="x", tts_api_key="x"))


def test_vad_activity_does_not_restart_the_idle_clock():
    s = _session()
    s.last_idle_reset_time = time.time() - 30
    s.last_activity_time = time.time()               # what a noise burst does
    assert time.time() - s.last_idle_reset_time >= 30


def test_state_change_and_reset_restart_the_idle_clock():
    s = _session()
    s.last_idle_reset_time = time.time() - 30
    s.set_state("listening")
    assert time.time() - s.last_idle_reset_time < 1
    s.last_idle_reset_time = time.time() - 30
    s.reset_session()
    assert time.time() - s.last_idle_reset_time < 1


def test_silent_session_is_prompted_then_ended():
    import test_stt_failure_handling as h
    orig = h.VoiceSettings
    h.VoiceSettings = lambda **kw: orig(idle_timeout_seconds=0.6,
                                        idle_prompts=["Are you still there?"], **kw)
    try:
        settings, seen = _run(_FakeSTT([]), until="session_ended")
    finally:
        h.VoiceSettings = orig
    texts = [m.get("text") for m in seen if m["type"] == "transcript"]
    assert "Are you still there?" in texts, texts
    assert settings.idle_goodbye in texts, texts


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
