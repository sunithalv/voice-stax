# VoiceStax/utils/exceptions.py

class VoiceStaxError(Exception):
    """Base class for all VoiceStax exceptions."""
    pass

# ------------------ Configuration Exceptions ----------------
class ConfigurationError(VoiceStaxError):
    """Raised for configuration-related errors."""
    pass

class ProviderInitializationError(VoiceStaxError):
    """Raised when a provider cannot be initialized."""
    pass

class ProviderNotSupportedError(VoiceStaxError):
    """Raised when an unsupported provider is requested."""
    pass

class ProviderPermanentError(VoiceStaxError):
    """A provider failure that retrying will not fix.

    Examples: quota or credits used up, invalid or revoked API key, unknown
    voice or model. Each provider maps its own error codes to this; the core
    then ends the session cleanly instead of failing on every turn.

    Attributes:
        capability: "stt", "llm" or "tts".
        reason: short machine-readable code, e.g. "quota_exceeded".
        detail: provider's own message, for logs only.
    """

    def __init__(self, capability: str, reason: str, detail: str = ""):
        self.capability = capability
        self.reason = reason
        self.detail = detail
        message = f"{capability.upper()} provider failed permanently: {reason}"
        if detail:
            message += f" ({detail})"
        super().__init__(message)

# ------------------ STT Exceptions ----------------
class STTError(VoiceStaxError):
    """Raised for errors in speech-to-text provider."""
    pass

class STTConnectionError(STTError):
    """Raised when STT provider connection fails."""
    pass

class STTStreamingError(STTError):
    """Raised for STT streaming errors."""
    pass

class STTValidationError(STTError):
    """Raised for STT validation errors (e.g., invalid API key)."""
    pass

class STTPermanentError(ProviderPermanentError, STTError):
    """STT failure that retrying will not fix (bad key, no funds, bad parameters)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__("stt", reason, detail)

# ------------------ TTS Exceptions ----------------
class TTSError(VoiceStaxError):
    """Raised for errors in text-to-speech provider."""
    pass

class TTSConnectionError(TTSError):
    """Raised when TTS provider connection fails."""
    pass

class TTSStreamingError(TTSError):
    """Raised for TTS streaming errors."""
    pass

class TTSValidationError(TTSError):
    """Raised for TTS validation errors (e.g., invalid API key)."""
    pass

class TTSPermanentError(ProviderPermanentError, TTSError):
    """TTS failure that retrying will not fix (quota used up, invalid key, unknown voice)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__("tts", reason, detail)

# ------------------ LLM Exceptions ----------------
class LLMError(VoiceStaxError):
    """Raised for LLM request failures."""
    pass

class LLMConnectionError(LLMError):
    """Raised when LLM provider connection fails."""
    pass

class LLMStreamingError(LLMError):
    """Raised for LLM streaming errors."""
    pass

class LLMValidationError(LLMError):
    """Raised for LLM validation errors (e.g., invalid API key)."""
    pass

class LLMPermanentError(ProviderPermanentError, LLMError):
    """LLM failure that retrying will not fix (invalid key, no access, unknown model)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__("llm", reason, detail)

# ------------------ Audio Exceptions ----------------
class AudioError(VoiceStaxError):
    """Raised for audio processing errors."""
    pass

class AudioProcessingError(AudioError):
    """Raised when audio processing fails."""
    pass

# ------------------ Session Exceptions ----------------
class SessionError(VoiceStaxError):
    """Raised for session management errors."""
    pass

class SessionStateError(SessionError):
    """Raised for invalid session state transitions."""
    pass

# ------------------ WebSocket Exceptions ----------------
class WebSocketError(VoiceStaxError):
    """Raised for WebSocket-related errors."""
    pass

class WebSocketConnectionError(WebSocketError):
    """Raised when WebSocket connection fails."""
    pass
