"""Offline tests for which environment variables VoiceSettings reads.

Run:  python tests/test_settings_env.py   (pytest also works)
"""

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voicestax import VoiceSettings


@contextmanager
def _env(dotenv="", **variables):
    """Only these variables and this .env file, in an empty folder."""
    saved, cwd = dict(os.environ), os.getcwd()
    names = {n.lower() for n in VoiceSettings.model_fields}
    for key in list(os.environ):
        if key.lower() in names or key.lower().startswith("voicestax_"):
            del os.environ[key]
    os.environ.update(variables)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, ".env").write_text(dotenv, encoding="utf-8")
        os.chdir(folder)
        try:
            yield
        finally:
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(saved)


def test_unrelated_variables_are_ignored():
    with _env(LANGUAGE="en_US:en", LOG_LEVEL="DEBUG", APP_NAME="host app"):
        s = VoiceSettings()
        assert (s.language, s.log_level, s.app_name) == ("en", "INFO", "VoiceStax")


def test_prefixed_variables_are_read_from_env_and_dotenv():
    with _env(dotenv="VOICESTAX_APP_NAME=from file\nLOG_LEVEL=DEBUG\n",
              VOICESTAX_LANGUAGE="hi"):
        s = VoiceSettings()
        assert (s.language, s.app_name, s.log_level) == ("hi", "from file", "INFO")


def test_api_keys_need_no_prefix():
    with _env(dotenv="STT_API_KEY=file-stt\nLLM_API_KEY=file-llm\n", TTS_API_KEY=" env-tts "):
        s = VoiceSettings()
        assert (s.stt_api_key, s.llm_api_key, s.tts_api_key) == ("file-stt", "file-llm", "env-tts")


def test_values_passed_in_code_win():
    with _env(dotenv="STT_API_KEY=file\n", STT_API_KEY="env", VOICESTAX_LANGUAGE="hi"):
        s = VoiceSettings(stt_api_key="code", language="ml")
        assert (s.stt_api_key, s.language) == ("code", "ml")
        assert "stt_api_key" in s.model_fields_set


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
