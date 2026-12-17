"""Offline tests: voicestax must not take over a host application's logging.

Run:  python tests/test_logging_setup.py   (pytest also works)
"""

import logging
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voicestax import VoiceSettings, create_voice_app, setup_logging
from voicestax.utils import logger as L

KEYS = dict(stt_api_key="x", llm_api_key="x", tts_api_key="x")


@contextmanager
def _clean_logging():
    """A process with no logging set up, working in an empty folder."""
    root, log = logging.getLogger(), logging.getLogger("voicestax")
    saved = (root.handlers[:], log.handlers[:], log.level, log.propagate, os.getcwd())
    root.handlers.clear()
    log.handlers[:] = [logging.NullHandler()]
    log.setLevel(logging.NOTSET)
    log.propagate = True
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            yield Path(folder), root, log
        finally:
            _stop_writer()
            os.chdir(saved[4])
            root.handlers[:], log.handlers[:] = saved[0], saved[1]
            log.setLevel(saved[2])
            log.propagate = saved[3]


def _stop_writer():
    if L._listener is not None:
        L._listener.stop()                      # flushes the queue
        for handler in L._listener.handlers:
            handler.close()
        L._listener = None


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_standalone_app_logs_to_the_working_folder():
    with _clean_logging() as (folder, _, _):
        create_voice_app(VoiceSettings(**KEYS))
        _stop_writer()
        assert "Creating VoiceStax" in (folder / "voicestax.log").read_text(encoding="utf-8")


def test_host_logging_receives_messages_and_no_file_is_made():
    with _clean_logging() as (folder, root, log):
        host = _Collect()
        root.addHandler(host)
        root.setLevel(logging.INFO)
        create_voice_app(VoiceSettings(**KEYS))
        assert any("Creating VoiceStax" in m for m in host.messages), host.messages
        assert log.propagate and not (folder / "voicestax.log").exists()


def test_explicit_setup_logging_is_not_overridden():
    with _clean_logging() as (folder, _, _):
        setup_logging(mode="file", log_file=folder / "mine.log")
        create_voice_app(VoiceSettings(**KEYS))
        _stop_writer()
        assert "Creating VoiceStax" in (folder / "mine.log").read_text(encoding="utf-8")
        assert not (folder / "voicestax.log").exists()


def test_explicit_log_level_applies_under_host_logging():
    with _clean_logging() as (_, root, log):
        root.addHandler(_Collect())
        create_voice_app(VoiceSettings(log_level="WARNING", **KEYS))
        assert log.level == logging.WARNING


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
