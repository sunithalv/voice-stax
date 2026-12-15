"""ElevenLabs text-to-speech provider.

This module implements speech generation using the ElevenLabs TTS API.
It validates the configured TTS parameters and provides API key
validation and streaming speech generation through the TTS lifecycle.
"""

from typing import Any

import httpx
from elevenlabs.client import ElevenLabs
from elevenlabs.core.api_error import ApiError

from voicestax.providers.tts.base import BaseTTSProvider
from voicestax.utils.exceptions import (
    TTSConnectionError,
    TTSPermanentError,
    TTSStreamingError,
    TTSValidationError,
)
from voicestax.utils.logger import logger
from voicestax.utils.http import SSL_CONTEXT

import hashlib
_VALIDATED_KEYS: set[str] = set()

# HTTP statuses that fail the same way on every retry: invalid key or quota
# used up (401), payment required (402), forbidden (403), unknown voice or
# model (404), invalid parameters (422). 429 and 5xx are temporary.
_PERMANENT_HTTP_STATUS = {401, 402, 403, 404, 422}

# ElevenLabs reason codes that mean the session's settings or account are
# unusable, whatever the HTTP status. An unknown voice_id, for example, comes
# back as HTTP 400 "invalid_uid". Other 400s (e.g. a text-length limit) depend
# on the text of one turn and stay temporary.
_PERMANENT_REASONS = {
    "quota_exceeded",
    "invalid_api_key",
    "payment_required",
    "detected_unusual_activity",
    "missing_permissions",
    "voice_not_found",
    "model_not_found",
    "invalid_uid",
}


def _error_detail(exc: ApiError) -> tuple[str | None, str]:
    """Return (status code, message) from an ElevenLabs error body.

    ElevenLabs errors look like {"detail": {"status": "quota_exceeded",
    "message": "..."}}; other bodies are returned as text.
    """
    body = exc.body
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        return detail.get("status"), str(detail.get("message", ""))[:200]
    return None, (str(body)[:200] if body else "")


def _permanent_reason(exc: ApiError) -> str | None:
    """Reason code if this error will not go away by retrying, else None."""
    status, _ = _error_detail(exc)
    if exc.status_code in _PERMANENT_HTTP_STATUS or status in _PERMANENT_REASONS:
        return status or f"http_{exc.status_code}"
    return None


class ElevenLabsTTSProvider(BaseTTSProvider):
    """ElevenLabs-based TTS provider."""

    DEFAULTS: dict[str, Any] = {
        # ElevenLabs TTS parameters.
        "voice_id": "EXAVITQu4vr4xnSDxMaL",
        "model_id": "eleven_flash_v2_5",
        "output_format": "pcm_24000",
    }

    def __init__(
        self,
        api_key: str,
        log_prefix: str,
        **kwargs: Any,
    ):
        """Initialize the ElevenLabs TTS provider.

        Provider defaults can be overridden through ``**kwargs``.

        Args:
            api_key: ElevenLabs API key.
        """

        if not api_key:
            raise TTSValidationError(
                "ElevenLabs API key is required"
            )
        
        self._key_id = "elevenlabs:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
            
        self.log_prefix = log_prefix

        # Provider defaults can be overridden by values supplied through
        # VoiceSettings.tts_config.
        self.config: dict[str, Any] = {
            **self.DEFAULTS,
            **kwargs,
        }

        self.validate_config(self.config)

        # Values required directly by VoiceStax.
        self.voice_id = self.config["voice_id"]
        self.model_id = self.config["model_id"]
        self.output_format = self.config["output_format"]
        
        self.extra_config = {
                    key: value
                    for key, value in self.config.items()
                    if key not in self.DEFAULTS
                }

        # Client initialization.
        self.client = ElevenLabs(
            api_key=api_key,
            httpx_client=httpx.Client(
                timeout=httpx.Timeout(connect=5.0, read=6.0, write=5.0, pool=5.0),
                limits=httpx.Limits(keepalive_expiry=30.0),
                verify=SSL_CONTEXT,
            ),
        )

        logger.debug(
            "%s [ElevenLabs] ElevenLabs TTS provider initialized. "
            "voice_id=%s, model_id=%s, output_format=%s, "
            "extra_config_keys=%s",
            self.log_prefix,
            self.voice_id,
            self.model_id,
            self.output_format,
            sorted(self.extra_config.keys()),
        )

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate configuration required by VoiceStax."""

        voice_id = config.get("voice_id")

        if not voice_id:
            logger.error(
                "%s [ElevenLabs] ElevenLabs voice ID is required",
                self.log_prefix,
            )
            raise TTSValidationError(
                "ElevenLabs voice_id is required"
            )

        model_id = config.get("model_id")

        if not model_id:
            logger.error(
                "%s [ElevenLabs] ElevenLabs model ID is required",
                self.log_prefix,
            )
            
            raise TTSValidationError(
                "ElevenLabs model_id is required"
            )

        output_format = config.get("output_format")

        if not output_format:
            logger.error(
                "%s [ElevenLabs] ElevenLabs output format is required",
                self.log_prefix,
            )
            raise TTSValidationError(
                "ElevenLabs output_format is required"
            )

        

    def validate_api_key(self) -> bool:
        """Validate the ElevenLabs API key."""
        
        if self._key_id in _VALIDATED_KEYS:
            logger.debug("%s [ElevenLabs] API key already validated; skipping", self.log_prefix)
            return True

        try:
            logger.debug("%s [ElevenLabs] Validating API key", self.log_prefix)

            self.client.voices.get_all()

            logger.info(
                "%s [ElevenLabs] API key validation successful",
                self.log_prefix,
            )
            _VALIDATED_KEYS.add(self._key_id)
            return True

        except (httpx.ConnectError, httpx.TimeoutException) as e:
            logger.error(
                "%s [ElevenLabs] API connection failed during validation: %s",
                self.log_prefix,
                e,
            )
            raise TTSConnectionError(
                f"Failed to connect to ElevenLabs API: {e}"
            ) from e

        except Exception as e:
            logger.error(
                "%s [ElevenLabs] API validation failed: %s",
                self.log_prefix,
                e,
            )
            raise TTSValidationError(
                f"ElevenLabs API validation failed: {e}"
            ) from e
    
    def warmup(self) -> None:
        """Synthesize a few characters so the connection and voice/model are warm.

        Raises TTSPermanentError if the request can never work (quota used up,
        invalid key, unknown voice). Other failures are only logged.
        """
        try:
            for _ in self.client.text_to_speech.convert(
                text="Hi.",
                voice_id=self.voice_id,
                model_id=self.model_id,
                output_format=self.output_format,
            ):
                pass  # consume fully so the connection returns to the pool
            logger.info("%s [ElevenLabs] Warm-up complete", self.log_prefix)
        except ApiError as exc:
            # str(exc) includes every HTTP header; log only what matters.
            status, message = _error_detail(exc)
            logger.warning("%s [ElevenLabs] Warm-up failed: HTTP %s %s: %s",
                           self.log_prefix, exc.status_code, status, message)
            reason = _permanent_reason(exc)
            if reason:
                raise TTSPermanentError(reason, message) from exc
        except Exception as exc:
            logger.warning("%s [ElevenLabs] Warm-up failed (ignored): %s: %s",
                           self.log_prefix, type(exc).__name__, str(exc)[:200])
    
    def _iter_with_retry(self, params):
        for attempt in (1, 2):
            got_audio = False
            try:
                for chunk in self.client.text_to_speech.convert(**params):
                    got_audio = True
                    yield chunk
                return
            except (httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ConnectError) as exc:
                if got_audio or attempt == 2:
                    raise
                logger.warning("%s [ElevenLabs] TTS connection error before first audio, "
                            "retrying once: %s", self.log_prefix, exc)
            except ApiError as exc:
                status, message = _error_detail(exc)
                reason = _permanent_reason(exc)
                if reason is not None:
                    logger.error("%s [ElevenLabs] Permanent TTS failure: HTTP %s reason=%s: %s",
                                 self.log_prefix, exc.status_code, reason, message)
                    raise TTSPermanentError(reason, message) from exc
                raise TTSStreamingError(
                    f"ElevenLabs returned HTTP {exc.status_code} "
                    f"({status or 'error'}): {message}"
                ) from exc

    def stream_tts(self, text: str):
        """Generate TTS audio as a stream.

        Returns:
            Iterator of audio chunks generated by ElevenLabs.
        """

        logger.info(
            "%s [ElevenLabs] Generating speech "
            "(voice=%s, model=%s, format=%s, chars=%d)",
            self.log_prefix,
            self.voice_id,
            self.model_id,
            self.output_format,
            len(text),
        )

        try:
            params = {
                "text": text,
                "voice_id": self.voice_id,
                "model_id": self.model_id,
                "output_format": self.output_format,
            }

            # Pass any additional provider-specific configuration
            # through to ElevenLabs.

            params.update(self.extra_config)

            logger.debug(
                "%s [ElevenLabs] Calling text_to_speech.convert()",
                self.log_prefix,
            )

            response = self._iter_with_retry(params)

            logger.debug(
                "%s [ElevenLabs] text_to_speech.convert() returned response type=%s",
                self.log_prefix,
                type(response),
            )

            return response

        except (httpx.ConnectError, httpx.TimeoutException) as e:
            logger.error(
                "%s [ElevenLabs] Connection failed during TTS: %s",
                self.log_prefix,
                e,
            )
            raise TTSConnectionError(
                f"Failed to connect to ElevenLabs API during TTS: {e}"
            ) from e

        except Exception as e:
            logger.error(
                "%s [ElevenLabs] TTS streaming failed: %s",
                self.log_prefix,
                e,
            )
            raise TTSStreamingError(
                f"ElevenLabs TTS streaming failed: {e}"
            ) from e