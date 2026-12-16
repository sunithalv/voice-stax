"""Decides which microphone frames go to STT.

The VAD flickers inside a sentence, especially over loud playback, so sending
only the frames it flags as speech hands STT chopped audio (quiet words and the
gaps between them vanish). Instead, once the VAD confirms an utterance, every
frame is sent until it ends, preceded by a short pre-roll that covers the
confirmation frames and any clipped start. Nothing is sent outside an utterance.
"""

from collections import deque


class UtteranceAudioGate:
    def __init__(self, pre_roll_frames: int = 15) -> None:
        self._pre_roll: deque[bytes] = deque(maxlen=max(0, pre_roll_frames))
        self.frames_sent = 0          # frames sent in the current utterance
        self.speech_frames = 0        # of those, frames the VAD flagged as speech

    def push(self, frame: bytes, is_speech: bool, in_speech: bool,
             started: bool, ended: bool) -> bytes:
        """Return the audio to forward to STT for this frame (maybe empty).

        `in_speech` is the VAD manager state after processing the frame, so it is
        already True on the confirming frame and False on the ending frame.
        """
        if not (in_speech or ended):
            self._pre_roll.append(frame)
            return b""
        out = bytearray()
        if started:
            self.frames_sent = 0
            self.speech_frames = 0
            for old in self._pre_roll:
                out.extend(old)
            self.frames_sent += len(self._pre_roll)
            self._pre_roll.clear()
        out.extend(frame)
        self.frames_sent += 1
        self.speech_frames += int(is_speech)
        return bytes(out)

    def reset(self) -> None:
        self._pre_roll.clear()
        self.frames_sent = 0
        self.speech_frames = 0
