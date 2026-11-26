from voicestax.session.voice_session import SessionData
from voicestax.utils.logger import logger

FILLERS = {"hmm", "hm", "uh", "um", "yeah", "ok", "okay", "ah", "oh", "mm"}
INTERRUPT_WORDS = {"stop", "wait", "pause"}      

class BargeInManager:
    """Detect barge-in requests during assistant speech."""

    def __init__(self, session: SessionData):
        self.session = session
    
    @staticmethod
    def _real_words(text: str) -> list[str]:
        words = [w.strip(".,!?;:'\"").lower() for w in text.split()]
        return [w for w in words if w and w not in FILLERS]

    def _is_meaningful(self, text: str) -> bool:
        real = self._real_words(text)
        return len(real) >= 2 or any(w in INTERRUPT_WORDS for w in real)

    def is_noise_while_speaking(self, text: str) -> bool:
        return self.session.is_speaking and not self._is_meaningful(text)

    def handle_user_input(self, text: str) -> bool:
        """
        Detect whether an incoming transcript interrupts assistant speech.

        Returns:
            True if the transcript arrived while the assistant was speaking.
        """

        # Prevent the assistant's own voice or echo from causing an interruption.
        if self.session.ignore_barge_in_once:
            logger.debug(
                "%s Ignoring one transcript after TTS completion",
                self.session.log_prefix(),
            )
            self.session.ignore_barge_in_once = False
            return False

        # If the user speaks while assistant is speaking, check if it's meaningful.
        if self.session.is_speaking and self._is_meaningful(text):    
            logger.info("%s Barge-in detected: '%s'", self.session.log_prefix(), text)
            return True
        return False
