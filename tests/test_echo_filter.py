"""Offline tests for the text echo filter used for barge-in.

Run:  python tests/test_echo_filter.py   (pytest also works)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, for standalone runs

from voicestax.utils.echo_filter import EchoReference, is_restatement, strip_echo_prefix, user_words

REPLY = "Computer vision covers image recognition, object detection and more."


def _ref(text=REPLY):
    ref = EchoReference()
    ref.add_text(text)
    return ref


def test_echo_of_the_reply_is_ignored():
    ref = _ref()
    words = REPLY.split()
    for end in range(1, len(words) + 1):          # partials grow word by word
        assert user_words(" ".join(words[:end]), ref) == [], words[:end]


def test_phrase_said_once_is_ignored():
    assert user_words("Image recognition.", _ref()) == []


def test_repeated_phrase_counts_as_user():
    assert user_words("Image recognition. Image recognition.", _ref()) == ["image", "recognition"]


def test_repeated_single_word_cancels():
    # Neither copy matches a word pair of the reply, so both count.
    assert user_words("recognition recognition", _ref()) == ["recognition"] * 2


def test_repeat_after_the_echo():
    text = "covers image recognition image recognition"
    assert user_words(text, _ref()) == ["image", "recognition"]


def test_reply_using_phrase_twice_needs_three():
    ref = _ref("Image recognition is popular. Image recognition is useful.")
    assert user_words("image recognition image recognition", ref) == []
    assert len(user_words("image recognition image recognition image recognition", ref)) == 2


def test_new_words_and_fillers_unchanged():
    ref = _ref()
    assert user_words("tell me about image recognition", ref) == ["me", "about"]
    assert user_words("okay um okay", ref) == []


def test_final_strips_only_the_echo_copy():
    ref = _ref()
    assert strip_echo_prefix("Image recognition.", ref) == ""
    assert strip_echo_prefix("Image recognition. Image recognition.", ref) == "Image recognition."


def test_clear_forgets_counts():
    ref = _ref()
    ref.clear()
    assert user_words("image recognition", ref) == ["image", "recognition"]


def test_restatement_of_the_current_question():
    q = "Can you tell me the details about computer vision?"
    assert is_restatement("Can you tell me the details about company", q)
    assert is_restatement("Can you tell me the details about computer vision", q)


def test_real_continuation_is_not_a_restatement():
    q = "Can you tell me the details about computer vision?"
    assert not is_restatement("and also tell me about cars", q)
    assert not is_restatement("what about speech recognition", q)
    assert not is_restatement("stop", q)
    assert not is_restatement("Can you tell me", None)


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
