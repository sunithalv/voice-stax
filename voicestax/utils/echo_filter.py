"""Text-based echo rejection for barge-in.

While the assistant speaks, STT stays open. Words STT hears that are part of the
assistant's own reply (its echo) are ignored; any other word is the user.
Echo cannot contain a word more often than the reply did, so extra copies of a
reply word are the user too (someone repeating "image recognition" to cut in).
"""

import re
from collections import Counter

FILLERS = {"hmm", "hm", "uh", "um", "umm", "uhh", "er", "yeah", "ok", "okay", "ah", "oh", "mm"}
INTERRUPT_WORDS = {"stop", "wait", "pause"}

_NON_WORD = re.compile(r"[^a-z0-9']")


def _norm(token: str) -> str:
    return _NON_WORD.sub("", token.lower())


def words_of(text: str) -> list[str]:
    return [w for w in (_norm(t) for t in (text or "").split()) if w]


class EchoReference:
    """Words and word pairs of the reply the assistant is speaking."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._last = ""
        self.counts: Counter[str] = Counter()     # its keys are the vocabulary
        self.bigrams: set[tuple[str, str]] = set()

    def add_text(self, text: str) -> None:
        for w in words_of(text):
            self.counts[w] += 1
            if self._last:
                self.bigrams.add((self._last, w))
            self._last = w


def _user_flags(words: list[str], ref: EchoReference) -> list[bool]:
    """True for words that are NOT explained by the assistant's own text."""
    n = len(words)
    flags = []
    heard: Counter[str] = Counter()
    for i, w in enumerate(words):
        heard[w] += 1
        echo = False
        # A copy beyond the number of times the reply said it is never echo.
        if heard[w] <= ref.counts[w]:
            if n == 1:
                echo = True
            else:
                left = i > 0 and (words[i - 1], w) in ref.bigrams
                right = i < n - 1 and (w, words[i + 1]) in ref.bigrams
                echo = left or right
        flags.append(not echo)
    return flags


def user_words(text: str, ref: EchoReference, tail: int = 4) -> list[str]:
    """Non-echo, non-filler words among the last `tail` words of a partial."""
    words = words_of(text)
    flags = _user_flags(words, ref)      # whole text, so repeats are counted
    pairs = list(zip(words, flags))[-tail:]
    return [w for w, f in pairs if f and w not in FILLERS]


def is_interrupt_only(text: str) -> bool:
    """True if the text is only interrupt words, ignoring fillers ("Stop.", "Uh, wait")."""
    words = [w for w in words_of(text) if w not in FILLERS]
    return bool(words) and all(w in INTERRUPT_WORDS for w in words)


def strip_echo_prefix(text: str, ref: EchoReference) -> str:
    """Drop leading words that are the assistant's echo. '' if nothing is left."""
    tokens = (text or "").split()
    idx, words = [], []
    for i, tok in enumerate(tokens):
        w = _norm(tok)
        if w:
            idx.append(i)
            words.append(w)
    flags = _user_flags(words, ref)
    for k, (w, f) in enumerate(zip(words, flags)):
        if f and w not in FILLERS:
            return " ".join(tokens[idx[k]:])
    return ""