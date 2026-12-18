"""Offline tests for the optional WebSocket authenticate hook.

The real route runs with fake providers; a rejected client must never cause a
provider to be created.

Run:  python tests/test_authentication.py   (pytest also works)
"""

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from test_stt_failure_handling import _FakeSTT
from test_tts_failure_handling import _provider as _tts_provider

from voicestax.api import websocket_routes as routes
from voicestax.config.settings import VoiceSettings


def _connect(authenticate, path="/ws/chat"):
    """Returns (first server message or None, providers created, sessions, close code)."""
    async def no_validation(items):
        return None

    created, sessions = [], []

    class RecordingSession(routes.SessionData):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            sessions.append(self)

    def stt(**kw):
        created.append("stt")
        return _FakeSTT([])

    def tts(**kw):
        created.append("tts")
        return _tts_provider(None)

    originals = (routes.get_stt_provider, routes.get_tts_provider,
                 routes.ensure_all_valid, routes.SessionData)
    routes.get_stt_provider, routes.get_tts_provider = stt, tts
    routes.ensure_all_valid, routes.SessionData = no_validation, RecordingSession
    try:
        app = FastAPI()
        settings = VoiceSettings(stt_api_key="x", llm_api_key="x", tts_api_key="x",
                                 tts_warmup=False)
        app.include_router(routes.create_router(
            settings, custom_llm_provider=object(), authenticate=authenticate))
        try:
            with TestClient(app).websocket_connect(path) as ws:
                return ws.receive_json(), created, sessions, None
        except WebSocketDisconnect as exc:
            return None, created, sessions, exc.code
    finally:
        (routes.get_stt_provider, routes.get_tts_provider,
         routes.ensure_all_valid, routes.SessionData) = originals


def _accepted(result):
    first, created, sessions, code = result
    assert first == {"type": "system_ready"}, result
    assert code is None and len(sessions) == 1
    return sessions[0]


def _refused(result):
    first, created, sessions, code = result
    assert first is None and code == 1008, result
    assert created == [] and sessions == [], f"providers or session created: {created}"


def test_without_a_hook_everyone_is_accepted():
    session = _accepted(_connect(None))
    assert session.caller is None


def test_true_accepts_without_details():
    assert _accepted(_connect(lambda ws: True)).caller is None


def test_dict_is_kept_on_the_session():
    session = _accepted(_connect(lambda ws: {"user_id": 7, "role": "admin"}))
    assert session.caller == {"user_id": 7, "role": "admin"}
    assert session.session_id and session.session_id != 7      # separate identities


def test_async_hook_is_awaited():
    async def authenticate(ws):
        await asyncio.sleep(0.05)
        return {"user_id": 9}
    assert _accepted(_connect(authenticate)).caller == {"user_id": 9}


def test_hook_can_read_the_request():
    seen = {}

    def authenticate(ws):
        seen["token"] = ws.query_params.get("token")
        return seen["token"] == "good"

    _accepted(_connect(authenticate, "/ws/chat?token=good"))
    _refused(_connect(authenticate, "/ws/chat?token=bad"))
    _refused(_connect(authenticate, "/ws/chat"))


def test_false_and_none_refuse():
    _refused(_connect(lambda ws: False))
    _refused(_connect(lambda ws: None))


def test_fails_closed_on_errors_and_odd_results():
    def boom(ws):
        raise RuntimeError("auth service down")
    _refused(_connect(boom))
    _refused(_connect(lambda ws: "yes"))              # not True and not a dict
    _refused(_connect(lambda ws: object()))


def test_slow_hook_times_out_and_refuses():
    async def hangs(ws):
        await asyncio.sleep(5)
        return True
    old, routes.AUTH_TIMEOUT_S = routes.AUTH_TIMEOUT_S, 0.2
    try:
        started = time.monotonic()
        _refused(_connect(hangs))
        assert time.monotonic() - started < 3
    finally:
        routes.AUTH_TIMEOUT_S = old


def test_normal_hook_runs_off_the_event_loop():
    def authenticate(ws):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return True                      # no running loop here: a worker thread
        return False                         # would block the event loop
    _accepted(_connect(authenticate))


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
