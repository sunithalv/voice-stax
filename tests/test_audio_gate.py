"""Offline tests for which frames reach STT.

Run:  python tests/test_audio_gate.py   (pytest also works)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voicestax.core.vad_manager import VADManager
from voicestax.utils.audio_gate import UtteranceAudioGate


def _run(flags, pre_roll=15):
    """flags: per-frame VAD speech flags. Returns (frames sent as ids, gate)."""
    vad = VADManager(silence_threshold_ms=100, frame_duration_ms=20, max_utterance_ms=60000)
    gate = UtteranceAudioGate(pre_roll)
    sent = []
    for i, f in enumerate(flags):
        frame = bytes([i % 256]) * 4
        ev = vad.process_frame(f)
        out = gate.push(frame, f, vad.in_speech, "speech_started" in ev, "speech_ended" in ev)
        sent += [out[k] for k in range(0, len(out), 4)]
    return sent, gate


def test_nothing_is_sent_for_silence_or_blips():
    sent, _ = _run([False] * 20 + [True, True] + [False] * 20)   # 2 frames: not confirmed
    assert sent == []


def test_gaps_inside_an_utterance_are_kept():
    flags = [False] * 5 + [True] * 4 + [False, True, False, False, True] + [True] * 3 + [False] * 8
    sent, gate = _run(flags)
    # continuous from the pre-roll up to the end: no hole in the frame ids
    assert sent == list(range(sent[0], sent[-1] + 1))
    assert gate.frames_sent > gate.speech_frames


def test_pre_roll_covers_the_confirmation_frames():
    flags = [False] * 10 + [True] * 6 + [False] * 6
    sent, _ = _run(flags)
    assert sent[0] == 0                       # all 10 silent frames are within the 15 pre-roll
    sent, _ = _run(flags, pre_roll=3)
    assert sent[0] == 9                       # only the last 3 frames before the confirming one


def test_second_utterance_starts_clean():
    flags = [True] * 5 + [False] * 6 + [False] * 4 + [True] * 5 + [False] * 6
    sent, gate = _run(flags)
    assert sent[-1] == 24                     # ends with the silence that closed utterance 2
    assert sent[10:] == list(range(10, 25))   # utterance 2: pre-roll 10-16, then 17-24
    assert gate.frames_sent == 15             # counters restarted for utterance 2 (7 + 8)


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
