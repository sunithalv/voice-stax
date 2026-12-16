"""
Groq-backed LLM provider implementation.

This provider:
- Creates a Groq client.
- Streams chat completions.
- Keeps provider defaults inside the provider.
- Accepts arbitrary Groq-specific parameters through **kwargs.
- Logs provider lifecycle and streaming errors.
- Never logs the API key.
"""

from typing import Any

from groq import APIStatusError, Groq

import httpx

from voicestax.providers.llm.base import BaseLLMProvider
from voicestax.utils.exceptions import (
    LLMPermanentError,
    LLMStreamingError,
    LLMValidationError,
)
from voicestax.utils.logger import logger
from voicestax.utils.http import SSL_CONTEXT

import hashlib
_VALIDATED_KEYS: set[str] = set()

# Failures that will repeat on every turn. 429 and 5xx are not here: rate
# limits and server errors clear up on their own.
_PERMANENT_HTTP_STATUS = {401, 402, 403, 404}
_PERMANENT_REASONS = {
    "invalid_api_key",
    "model_not_found",
    "model_decommissioned",
    "model_terms_required",
    "organization_restricted",
    "blocked_api_access",
}


def _permanent_reason(exc: APIStatusError) -> str | None:
    """A short reason code if retrying cannot help, otherwise None."""
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error") if isinstance(body.get("error"), dict) else body
    code = str(error.get("code") or "")
    if exc.status_code in _PERMANENT_HTTP_STATUS or code in _PERMANENT_REASONS:
        return code or f"http_{exc.status_code}"
    return None


class GroqLLMProvider(BaseLLMProvider):
    """
    Groq LLM provider.

    Known parameters used directly by VoiceStax:

    - model
    - max_tokens

    Additional parameters are accepted through **kwargs and passed to:

        client.chat.completions.create(...)

    This allows users to supply new Groq parameters without requiring
    a VoiceStax source-code update.

    Example:

        GroqLLMProvider(
            api_key="...",
            model="openai/gpt-oss-20b",
            max_tokens=120,
            temperature=0.2,
            top_p=0.9,
        )
    """

    DEFAULTS: dict[str, Any] = {
        "model": "openai/gpt-oss-20b",
        "max_tokens": 1024 ,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",    
    }


    def __init__(
        self,
        api_key: str,
        log_prefix: str,
        **kwargs: Any,
    ):
        """
        Initialize the Groq provider.

        The API key is required. Provider-specific parameters are merged
        with the defaults and stored for use during streaming.
        """

        if not api_key:
            raise LLMValidationError(
                "Groq API key is required"
            )
        
        self._key_id = "groq:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
        
        self.log_prefix = log_prefix

        # Merge provider defaults with user-supplied configuration.
        # User values override the defaults.
        self.config: dict[str, Any] = {
            **self.DEFAULTS,
            **kwargs,
        }

        self.validate_config(self.config)

        # Values directly used by VoiceStax.
        self.model = self.config["model"]
        self.max_tokens = self.config["max_tokens"]

        # Keep all additional provider-specific values. These will be
        # passed to Groq's chat completion endpoint.
        self.extra_config = {
            key: value
            for key, value in self.config.items()
            if key not in {"model", "max_tokens"}
        }

        # The client is created once and reused for the provider lifetime.
        # gives the synchronous SDK an explicit timeout rather than relying on its default
        self.client = Groq(api_key=api_key,
                        timeout=15.0,
                        http_client=httpx.Client(
                        timeout=15.0,
                        limits=httpx.Limits(keepalive_expiry=60.0),
                        verify=SSL_CONTEXT,
                        ),
                        )
                         
        logger.debug(
            "%s [Groq] Provider initialized. "
            "model=%s, max_tokens=%s, extra_config_keys=%s",
            self.log_prefix,
            self.model,
            self.max_tokens,
            sorted(self.extra_config.keys()),
        )

    def validate_config(self, config: dict[str, Any]) -> None:
        """
        Validate values that VoiceStax uses directly.

        Groq-specific parameters are not checked against a hardcoded
        allow-list. Groq remains responsible for validating supported
        parameter names and values when the request is made.
        """

        model = config.get("model")

        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                "Groq model must be a non-empty string"
            )

        max_tokens = config.get("max_tokens")

        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise ValueError(
                "Groq max_tokens must be a positive integer"
            )



    def validate_api_key(self) -> bool:
        """
        Validate the Groq API key.

        This performs a live API validation by requesting the available
        model list. Authentication or network failures are converted
        into LLMValidationError.
        """
        
        if self._key_id in _VALIDATED_KEYS:
            logger.debug("%s [Groq] API key already validated; skipping", self.log_prefix)
            return True

        logger.debug(
            "%s [Groq] Validating API key",
            self.log_prefix,
        )

        try:
            self.client.models.list()

            logger.info(
                "%s [Groq] API key validation succeeded",
                self.log_prefix,
            )
            _VALIDATED_KEYS.add(self._key_id)
            return True

        except Exception as exc:
            logger.error(
                "%s [Groq] API key validation failed: %s: %s",
                self.log_prefix,
                type(exc).__name__,
                exc,
            )

            raise LLMValidationError(
                f"Groq API validation failed: {exc}"
            ) from exc
    
    def warmup(self) -> None:
        """Send a 1-token request so the first real turn doesn't pay connection/cold-start cost.

        Raises LLMPermanentError if the request can never work (invalid key,
        unknown model). Other failures are only logged.
        """
        try:
            self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
            )
            logger.info("%s [Groq] Warm-up complete", self.log_prefix)
        except Exception as exc:
            logger.warning("%s [Groq] Warm-up failed: %s: %s",
                           self.log_prefix, type(exc).__name__, str(exc)[:200])
            reason = _permanent_reason(exc) if isinstance(exc, APIStatusError) else None
            if reason:
                raise LLMPermanentError(reason, str(exc)[:200]) from exc
    
    def _create_stream(
        self,
        messages,
        *,
        use_json_mode: bool,
    ):
        """Create a Groq streaming response."""

        if not messages:
            raise LLMStreamingError(
                "Groq messages cannot be empty"
            )

        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.max_tokens,
        }

        extra_config = dict(self.extra_config)

        # Remove strict JSON mode only for the recovery request.
        if not use_json_mode:
            extra_config.pop("response_format", None)

        params.update({k: v for k, v in extra_config.items() if v is not None})
        

        logger.debug(
            "%s [Groq] Starting chat stream. "
            "model=%s, json_mode=%s, message_count=%s, "
            "parameter_keys=%s",
            self.log_prefix,
            self.model,
            use_json_mode,
            len(messages),
            sorted(params.keys()),
        )

        try:
            response = self.client.chat.completions.create(
                **params
            )

            logger.debug(
                "%s [Groq] Chat stream created successfully",
                self.log_prefix,
            )

            return response

        except Exception as exc:
            logger.error(
                "%s [Groq] Chat streaming failed: %s: %s",
                self.log_prefix,
                type(exc).__name__,
                exc,
            )
            
            if "model_not_found" in str(exc):
                try:
                    available = [m.id for m in self.client.models.list().data
                                if not any(s in m.id.lower() for s in ("whisper", "guard", "tts", "orpheus", "safeguard"))]
                except Exception:
                    available = []
                logger.error(
                    "%s [Groq] Model %r is not available for this API key. Available chat models: %s. "
                    "Set llm_config={'model': '<one of these>'}.",
                    self.log_prefix, self.model, available,
                )

            reason = _permanent_reason(exc) if isinstance(exc, APIStatusError) else None
            if reason:
                raise LLMPermanentError(reason, str(exc)[:200]) from exc

            raise LLMStreamingError(
                f"Groq chat streaming failed: {exc}"
            ) from exc

    def stream_chat(self, messages):
        """Normal streaming request using configured JSON mode."""
        return self._create_stream(
            messages,
            use_json_mode=True,
        )

    def stream_chat_without_json_mode(self, messages):
        """Recovery request without Groq's strict JSON response format."""
        return self._create_stream(
            messages,
            use_json_mode=False,
        )