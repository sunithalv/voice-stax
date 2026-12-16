"""
AssemblyAI speech-to-text provider for streaming microphone audio.

Responsibilities:
- Connect to AssemblyAI's v3 streaming WebSocket.
- Send raw PCM audio.
- Receive partial and final transcripts.
- Support microphone mute/unmute while TTS is playing.
- Support forced turn completion.
- Pass provider-specific configuration through to AssemblyAI.
- Keep VoiceStax-internal configuration separate from AssemblyAI parameters.
"""

import asyncio
import json
from typing import Any, Callable, Optional
from urllib.parse import urlencode

import websockets
from websockets.sync.client import connect as sync_connect
import re
import time

from voicestax.providers.stt.base import BaseSTTProvider
from voicestax.utils.exceptions import (
    STTConnectionError,
    STTError,
    STTPermanentError,
    STTStreamingError,
)
from voicestax.utils.logger import logger

from voicestax.utils.http import SSL_CONTEXT 

TranscriptCallback = Callable[[str, bool], None]
ErrorCallback = Callable[[Exception], None]


# AssemblyAI reports account and key problems as close code 1008 *after* the
# connection is accepted, so the code and text decide, not the handshake.
_PERMANENT_HANDSHAKE_STATUS = {400, 401, 402, 403, 404}
_REASONS_BY_TEXT = (
    ("invalid api key", "invalid_api_key"),
    ("api key is disabled", "api_key_disabled"),
    ("insufficient funds", "insufficient_funds"),
    ("missing authorization", "missing_api_key"),
)


def _stream_error(code, message: str, temporary: type) -> Exception:
    """STTPermanentError if reconnecting cannot help, otherwise `temporary`."""
    text = str(message).lower()
    # A rejected setting (e.g. unknown speech_model in stt_config); seen live.
    if "user input validation error" in text:
        return STTPermanentError("invalid_settings", str(message)[:300])
    if code == 1008 and "too many" not in text:     # "too many sessions" clears up
        reason = next((r for needle, r in _REASONS_BY_TEXT if needle in text),
                      "unauthorized")
        return STTPermanentError(reason, str(message)[:200])
    return temporary(str(message))


class AssemblyAISTTProvider(BaseSTTProvider):
    """
    AssemblyAI streaming STT provider.
    Provider-specific parameters are accepted through **kwargs and passed
    to AssemblyAI as WebSocket query parameters.
    VoiceStax-internal settings are not sent to AssemblyAI. 
    """

    ASSEMBLYAI_WS_URL = "wss://streaming.assemblyai.com/v3/ws"

    # AssemblyAI connection parameters.
    DEFAULTS: dict[str, Any] = {
    "sample_rate": 16000,
    "encoding": "pcm_s16le",
    "speech_model": "assemblyai-stt-3-7-realtime-agent",
    "mode": "min_latency",
    # Legacy parameters, no longer sent (None values are skipped in the URL).
    "end_of_turn_confidence_threshold": None,
    "min_end_of_turn_silence_when_confident": None,
    # VoiceStax-internal: how long to hold an unformatted final turn.
    "formatted_transcript_wait_ms": 350,
    "final_fallback_timeout_s": 2.0,
}

    # These values are consumed by VoiceStax and must not be included
    # in the AssemblyAI WebSocket query string.
    INTERNAL_CONFIG_KEYS = {
        "formatted_transcript_wait_ms",
        "final_fallback_timeout_s"
    }

    def __init__(self, 
                 api_key: str, 
                 log_prefix: str, 
                 **kwargs: Any):
        """
        Initialize the AssemblyAI provider.

        Unknown kwargs are intentionally accepted. This allows users to
        supply newly introduced AssemblyAI parameters without requiring
        a VoiceStax source-code update.
        """

        if not api_key:
            raise STTConnectionError(
                "AssemblyAI API key is required"
            )

        self.api_key = api_key.strip()
        self.log_prefix = log_prefix

        # Provider defaults can be overridden by values supplied through
        # VoiceSettings.stt_config.
        self.config: dict[str, Any] = {
            **self.DEFAULTS,
            **kwargs,
        }

        self.validate_config(self.config)

        # Values required directly by VoiceStax.
        self.sample_rate = self.config["sample_rate"]
        self.encoding = self.config["encoding"]

        self.end_of_turn_confidence_threshold = self.config[
            "end_of_turn_confidence_threshold"
        ]

        self.min_end_of_turn_silence_when_confident = self.config[
            "min_end_of_turn_silence_when_confident"
        ]

        self.formatted_transcript_wait_ms = self.config[
            "formatted_transcript_wait_ms"
        ]

        # High-level provider state.
        self._is_listening = False
        self.is_streaming = False
        self._muted = False
        
        self.final_fallback_timeout_s = self.config["final_fallback_timeout_s"]
        self._final_seq = 0
        self._fallback_tasks: set[asyncio.Task] = set()
        self._dedupe_text = ""
        self._dedupe_until = 0.0
        self._last_audio_ts = 0.0
        self._last_partial_ts = 0.0
        self._on_transcript = None

        # Transcript state.
        self._last_partial = ""
        self._pending_unformatted = ""
        self._pending_unformatted_task: Optional[asyncio.Task] = None

        # WebSocket and task state.
        self._ws = None
        self._stream_task: Optional[asyncio.Task] = None
        self._cancel_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._force_endpoint_lock=asyncio.Lock()
        
        logger.debug(
            "%s [AssemblyAI] Connection configuration keys: %s",
            self.log_prefix,
            sorted(
                key
                for key in self.config
                if key not in self.INTERNAL_CONFIG_KEYS
            ),
        )

    def validate_config(self, config: dict[str, Any]) -> None:
        """Validate configuration values required by VoiceStax."""

        sample_rate = config.get("sample_rate")

        if (
            not isinstance(sample_rate, int)
            or isinstance(sample_rate, bool)
            or sample_rate <= 0
        ):
            raise ValueError(
                "AssemblyAI sample_rate must be a positive integer"
            )

        encoding = config.get("encoding")

        if not isinstance(encoding, str) or not encoding.strip():
            raise ValueError(
                "AssemblyAI encoding must be a non-empty string"
            )

        confidence = config.get("end_of_turn_confidence_threshold")
        if confidence is not None and (
            not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1
        ):
            raise ValueError(
                "AssemblyAI end_of_turn_confidence_threshold must be a number between 0 and 1"
            )

        silence_ms = config.get("min_end_of_turn_silence_when_confident")
        if silence_ms is not None and (
            not isinstance(silence_ms, int)
            or isinstance(silence_ms, bool)
            or silence_ms < 0
        ):
            raise ValueError(
                "AssemblyAI min_end_of_turn_silence_when_confident must be a non-negative integer"
            )

        formatted_wait_ms = config.get(
            "formatted_transcript_wait_ms"
        )

        if (
            not isinstance(formatted_wait_ms, int)
            or isinstance(formatted_wait_ms, bool)
            or formatted_wait_ms < 0
        ):
            raise ValueError(
                "formatted_transcript_wait_ms must be "
                "a non-negative integer"
            )
    
    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()

    def _emit_final(self, text: str, on_transcript) -> None:
        # Drop a real final that arrives after the fallback already delivered it.
        if time.monotonic() < self._dedupe_until:
            a, b = self._norm(text), self._norm(self._dedupe_text)
            aw, bw = a.split(), b.split()
            common = 0
            for x, y in zip(aw, bw):
                if x != y:
                    break
                common += 1
            if aw and bw and common >= 0.7 * min(len(aw), len(bw)) and len(aw) <= len(bw) + 3:
                logger.info("%s [AssemblyAI] Dropping late final already delivered "
                            "via fallback: %s", self.log_prefix, text)
                self._dedupe_until = 0.0
                return
        self._final_seq += 1
        on_transcript(text, True)

    async def _fallback_after(self, seq: int, on_transcript, timeout: float) -> None:
        try:
            t_force = time.monotonic()
            await asyncio.sleep(timeout)
            # If the user kept talking after ForceEndpoint, the turn is still open:
            # keep waiting (up to 30s total) instead of delivering a stale partial.
            while self._final_seq == seq and time.monotonic() - t_force < 30.0:
                recent = max(self._last_audio_ts, self._last_partial_ts)
                if recent > t_force and time.monotonic() - recent < 1.5:
                    await asyncio.sleep(0.25)
                    continue
                break
            if self._final_seq != seq:
                return                       # a real final arrived
            text = self._last_partial.strip()
            if not text:
                logger.info("%s [AssemblyAI] No final after ForceEndpoint and "
                            "no partial text; nothing to deliver", self.log_prefix)
                return
            self._last_partial = ""
            self._dedupe_text = text
            self._dedupe_until = time.monotonic() + 5.0
            self._final_seq += 1
            logger.warning("%s [AssemblyAI] No final turn after ForceEndpoint; "
                        "using last partial: %s", self.log_prefix, text)
            on_transcript(text, True)
        except asyncio.CancelledError:
            raise

    @property
    def is_ready(self) -> bool:
        """Return True when the AssemblyAI WebSocket is connected."""
        return self.is_streaming
    
    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def last_partial(self) -> str:
        return self._last_partial
    
    def warmup(self) -> None:
        """Open a stream and close it, to find permanent failures before a call.

        The API key check does not catch a rejected stt_config or used-up funds:
        AssemblyAI reports those only on the streaming connection. Raises
        STTPermanentError for them; other failures are only logged.
        """
        try:
            with sync_connect(
                self._build_stream_url(),
                additional_headers={"Authorization": self.api_key},
                ssl=SSL_CONTEXT,
                open_timeout=8,
                close_timeout=2,
            ) as ws:
                data = json.loads(ws.recv(timeout=8))        # Begin or Error
                if data.get("type") != "Error":
                    ws.send(json.dumps({"type": "Terminate"}))
                    logger.info("%s [AssemblyAI] Warm-up complete", self.log_prefix)
                    return
                error = _stream_error(data.get("error_code"), data.get("error", ""), STTError)
        except websockets.exceptions.ConnectionClosed as exc:
            close = exc.rcvd
            error = _stream_error(close.code if close else None, str(exc), STTError)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            error = (STTPermanentError(f"http_{status}", str(exc)[:200])
                     if status in _PERMANENT_HANDSHAKE_STATUS else exc)

        logger.warning("%s [AssemblyAI] Warm-up failed: %s: %s",
                       self.log_prefix, type(error).__name__, str(error)[:300])
        if isinstance(error, STTPermanentError):
            raise error

    def validate_api_key(self) -> bool:
        import httpx
        try:
            r = httpx.post(
                "https://token.assemblyai.com/v1/token",
                headers={"authorization": self.api_key, "content-type": "application/json"},
                json={"product": "streaming", "expires_in_seconds": 1},
                timeout=8.0,
                verify=SSL_CONTEXT,
            )
        except httpx.HTTPError as e:
            raise RuntimeError(f"could not reach AssemblyAI: {e}") from e
        if r.status_code in (401, 403,404):
            return False
        if r.status_code >= 400:
            raise RuntimeError(f"AssemblyAI returned HTTP {r.status_code}")
        return True

    def is_listening(self) -> bool:
        """Return whether the provider is currently listening."""
        return self._is_listening

    def mute(self) -> None:
        """
        Mute microphone audio while TTS is playing.

        The WebSocket remains connected, but audio chunks are ignored
        until unmute() is called.
        """
        self._muted = True
        self._last_partial = ""

        logger.debug("%s [AssemblyAI] Muted", self.log_prefix)

    def unmute(self) -> None:
        """Resume microphone audio after TTS finishes."""
        self._muted = False

        logger.debug("%s [AssemblyAI] Unmuted", self.log_prefix)

    
    async def send_audio(self, audio_chunk: bytes) -> None:
        """
        Send raw PCM16 audio to AssemblyAI in chunks of at most 960 ms.

        Splitting is performed here so that every caller, including
        barge-in replay, is protected from oversized audio messages.
        """

        if (
            not self.is_streaming
            or self._ws is None
            or not self._is_listening
        ):
            return

        if self._muted:
            return

        if not isinstance(audio_chunk, bytes):
            raise STTStreamingError(
                "AssemblyAI audio_chunk must be bytes"
            )

        if not audio_chunk:
            return

        # Current VoiceStax audio format: mono PCM16.
        bytes_per_second = self.sample_rate * 2

        if len(audio_chunk) % 2 != 0:
            raise STTStreamingError(
                "AssemblyAI PCM16 audio must contain complete samples"
            )

        # Use 960 ms rather than the exact 1000 ms limit,
        # leaving a small safety margin.
        max_chunk_bytes = (
            bytes_per_second * 960 // 1000
        )

        # Keep chunk boundaries aligned to 16-bit samples.
        max_chunk_bytes -= max_chunk_bytes % 2

        async with self._send_lock:
            if self._muted:
                return

            if not self.is_streaming or self._ws is None:
                return

            try:
                for offset in range(0, len(audio_chunk), max_chunk_bytes):
                    if self._muted:
                        break

                    if not self.is_streaming or self._ws is None:
                        break

                    chunk = audio_chunk[
                        offset:offset + max_chunk_bytes
                    ]

                    await self._ws.send(chunk)
                    self._last_audio_ts = time.monotonic()

                    logger.debug(
                        "%s [AssemblyAI] Audio chunk sent: "
                        "%d bytes (%.2f ms)",
                        self.log_prefix,
                        len(chunk),
                        len(chunk) / bytes_per_second * 1000,
                    )

            except websockets.exceptions.ConnectionClosed as exc:
                self.is_streaming = False
                self._is_listening = False

                logger.error(
                    "%s [AssemblyAI] WebSocket closed while "
                    "sending audio: %s",
                    self.log_prefix,
                    exc,
                )

                raise STTConnectionError(
                    f"AssemblyAI WebSocket closed: {exc}"
                ) from exc

            except Exception as exc:
                logger.exception(
                    "%s [AssemblyAI] Audio send failed",
                    self.log_prefix,
                )

                raise STTStreamingError(
                    f"Failed to send audio to AssemblyAI: {exc}"
                ) from exc


    def start_streaming(
        self,
        on_transcript: TranscriptCallback,
        on_error: ErrorCallback,
    ) -> None:
        """Start the AssemblyAI streaming task."""

        if self._is_listening:
            logger.debug(
                "%s [AssemblyAI] start_streaming ignored; "
                "provider is already listening",
                self.log_prefix,
            )
            return

        # Do not restart until the previous streaming task has finished.
        if self._stream_task is not None and not self._stream_task.done():
            logger.warning(
                "%s [AssemblyAI] Cannot start a new stream: "
                "previous stream is still shutting down",
                self.log_prefix,
            )
            return

        self._is_listening = True
        self.is_streaming = False
        self._cancel_event.clear()

        self._last_partial = ""
        self._pending_unformatted = ""

        if (
            self._pending_unformatted_task
            and not self._pending_unformatted_task.done()
        ):
            self._pending_unformatted_task.cancel()

        self._pending_unformatted_task = None
        
        self._on_transcript = on_transcript

        self._stream_task = asyncio.create_task(
            self._run_stream(
                on_transcript=on_transcript,
                on_error=on_error,
            )
        )

        logger.info(
            "%s [AssemblyAI] Streaming task started",
            self.log_prefix,
        )

    def stop_streaming(self) -> None:
        """
        Request that the streaming task stop.

        The receive loop is responsible for sending the termination
        message and cleaning up the WebSocket.
        """

        if not self._is_listening and not self.is_streaming:
            logger.debug(
                "%s [AssemblyAI] stop_streaming ignored; "
                "provider is already stopped",
                self.log_prefix,
            )
            return

        self._is_listening = False
        self.is_streaming = False
        self._cancel_event.set()

        logger.info(
            "%s [AssemblyAI] Streaming stop requested",
            self.log_prefix,
        )
        
    async def stop_streaming_and_wait(self) -> None:
        """Stop the AssemblyAI stream and wait for its cleanup to finish."""

        stream_task = self._stream_task

        if stream_task is None:
            return

        if stream_task is asyncio.current_task():
            return

        self.stop_streaming()

        try:
            await asyncio.shield(stream_task)

        except asyncio.CancelledError:
            if not stream_task.cancelled():
                raise

        logger.info(
            "%s [AssemblyAI] Streaming task shutdown completed",
            self.log_prefix,
        )

    def _build_stream_url(self) -> str:
        """
        Build the AssemblyAI WebSocket URL.

        All configuration values are passed through except values that
        are explicitly owned by VoiceStax.

        urlencode(..., doseq=True) supports list-valued parameters such
        as keyterms_prompt.
        """

        connection_params = {
            key: value
            for key, value in self.config.items()
            if key not in self.INTERNAL_CONFIG_KEYS
            and value is not None
        }

        query_string = urlencode(
            connection_params,
            doseq=True,
        )

        return f"{self.ASSEMBLYAI_WS_URL}?{query_string}"


    async def _run_stream(
        self,
        on_transcript: TranscriptCallback,
        on_error: ErrorCallback,
    ) -> None:
        """Maintain the AssemblyAI WebSocket connection and receive loop."""

        url = self._build_stream_url()

        headers = {
            "Authorization": self.api_key,
        }

        logger.info(
            "%s [AssemblyAI] Connecting to streaming service",
            self.log_prefix,
        )

        logger.debug(
            "%s [AssemblyAI] Connection configuration keys: %s",
            self.log_prefix,
            sorted(
                key
                for key in self.config
                if key not in self.INTERNAL_CONFIG_KEYS
            ),
        )

        try:
            async with websockets.connect(
                url,
                additional_headers=headers,
                ping_interval=10,
                ping_timeout=20,
                compression=None,
                ssl=SSL_CONTEXT,
            ) as websocket:
                self._ws = websocket
                self.is_streaming = True

                logger.info(
                    "%s [AssemblyAI] WebSocket connected",
                    self.log_prefix,
                )

                while self._is_listening:
                    cancel_task = asyncio.create_task(
                        self._cancel_event.wait()
                    )

                    receive_task = asyncio.create_task(
                        websocket.recv()
                    )

                    done, pending = await asyncio.wait(
                        [receive_task, cancel_task],
                        return_when=asyncio.FIRST_COMPLETED,
                    )

                    for task in pending:
                        task.cancel()

                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

                    if cancel_task in done:
                        logger.info(
                            "%s [AssemblyAI] Cancellation received",
                            self.log_prefix,
                        )

                        await self._terminate_session(websocket)
                        break

                    if receive_task not in done:
                        continue

                    try:
                        message = receive_task.result()

                    except websockets.exceptions.ConnectionClosed as exc:
                        logger.error(
                            "%s [AssemblyAI] WebSocket closed while "
                            "receiving: %s",
                            self.log_prefix,
                            exc,
                        )

                        close = exc.rcvd
                        on_error(
                            _stream_error(
                                close.code if close else None,
                                f"AssemblyAI connection closed: {exc}",
                                STTConnectionError,
                            )
                        )
                        break

                    except Exception as exc:
                        logger.exception(
                            "%s [AssemblyAI] Receive failed",
                            self.log_prefix,
                        )

                        on_error(
                            STTStreamingError(
                                f"AssemblyAI receive failed: {exc}"
                            )
                        )
                        break

                    data = self._parse_message(message)

                    if data is None:
                        continue

                    await self._handle_message(
                        data=data,
                        on_transcript=on_transcript,
                        on_error=on_error,
                    )

        except Exception as exc:
            logger.exception(
                "%s [AssemblyAI] Streaming connection failed",
                self.log_prefix,
            )

            # Avoid reporting a second error if the receive loop already
            # delivered an error callback and the provider was stopped.
            if self._is_listening:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in _PERMANENT_HANDSHAKE_STATUS:
                    on_error(STTPermanentError(f"http_{status}", str(exc)[:200]))
                else:
                    on_error(
                        STTStreamingError(
                            "AssemblyAI streaming failed. "
                            "Check your stt_config parameters and API key. "
                            f"Details: {exc}"
                        )
                    )

        finally:
            self._is_listening = False
            self.is_streaming = False
            self._ws = None
            pending_task = self._pending_unformatted_task

            if (
                pending_task
                and not pending_task.done()
            ):
                pending_task.cancel()
                await asyncio.gather(
                    pending_task,
                    return_exceptions=True,
                )

            self._pending_unformatted_task = None
            self._pending_unformatted = ""
            
            for t in list(self._fallback_tasks):
                t.cancel()

            logger.info(
                "%s [AssemblyAI] WebSocket closed and provider reset",
                self.log_prefix,
            )

    async def _terminate_session(self, websocket) -> None:
        """Ask AssemblyAI to terminate the current streaming session."""

        try:
            await websocket.send(
                json.dumps(
                    {
                        "type": "Terminate",
                    }
                )
            )

            logger.debug(
                "%s [AssemblyAI] Termination message sent",
                self.log_prefix,
            )

        except Exception as exc:
            # Termination can fail if the server has already closed the
            # connection. Cleanup still continues in the caller.
            logger.debug(
                "%s [AssemblyAI] Could not send termination message: %s",
                self.log_prefix,
                exc,
            )

    def _parse_message(
        self,
        message: Any,
    ) -> Optional[dict[str, Any]]:
        """Parse an AssemblyAI WebSocket message into a dictionary."""

        if isinstance(message, bytes):
            try:
                message = message.decode("utf-8")
            except UnicodeDecodeError:
                logger.warning(
                    "%s [AssemblyAI] Ignoring non-UTF-8 message",
                    self.log_prefix,
                )
                return None

        if not isinstance(message, str):
            logger.warning(
                "%s [AssemblyAI] Ignoring unexpected message type: %s",
                self.log_prefix,
                type(message).__name__,
            )
            return None

        try:
            data = json.loads(message)

        except json.JSONDecodeError:
            logger.warning(
                "%s [AssemblyAI] Ignoring invalid JSON message: %s",
                self.log_prefix,
                message[:200],
            )
            return None

        if not isinstance(data, dict):
            logger.warning(
                "%s [AssemblyAI] Ignoring non-object message: %s",
                self.log_prefix,
                type(data).__name__,
            )
            return None

        logger.debug(
            "%s [AssemblyAI] Received message type=%s",
            self.log_prefix,
            data.get("type"),
        )

        return data

    async def _handle_message(
        self,
        data: dict[str, Any],
        on_transcript: TranscriptCallback,
        on_error: ErrorCallback,
    ) -> None:
        """Handle one parsed AssemblyAI server message."""

        message_type = data.get("type", "")
        
        logger.debug(
            "%s [AssemblyAI] Event=%s text=%r "
            "end_of_turn=%s turn_is_formatted=%s",
            self.log_prefix,
            message_type,
            data.get("text", data.get("transcript", "")),
            data.get("end_of_turn"),
            data.get("turn_is_formatted"),
        )

        if message_type == "Begin":
            logger.info(
                "%s [AssemblyAI] Session began: id=%s",
                self.log_prefix,
                data.get("id"),
            )
            return
        
        if message_type == "SpeechStarted":
            # A new speech turn has started; discard partial text
            # retained from the previous turn.
            self._last_partial = ""
            self._last_partial_ts = 0.0
            logger.debug(
                "%s [AssemblyAI] Speech detected",
                self.log_prefix,
            )
            return

        if message_type == "PartialTranscript":
            text = data.get("text", data.get("transcript", "")).strip()           
            if text:
                self._last_partial = text
                self._last_partial_ts = time.monotonic()

                logger.debug(
                    "%s [AssemblyAI] Partial transcript: %s",
                    self.log_prefix,
                    text,
                )
                on_transcript(text, False)

            return

        if message_type == "Turn":
            await self._handle_turn(
                data=data,
                on_transcript=on_transcript,
            )
            return

        if message_type == "Termination":
            logger.info(
                "%s [AssemblyAI] Server terminated session: %s",
                self.log_prefix,
                data,
            )

            self._is_listening = False
            return

        if message_type.lower() == "error" or "error" in data:
            error_message = data.get(
                "error",
                str(data),
            )

            logger.error(
                "%s [AssemblyAI] Provider error (code=%s): %s",
                self.log_prefix,
                data.get("error_code"),
                error_message,
            )

            on_error(_stream_error(data.get("error_code"), error_message, STTError))
            self._is_listening = False
            return

        logger.debug(
            "%s [AssemblyAI] Unhandled message type: %s",
            self.log_prefix,
            message_type,
        )

    # Handle a single turn of speech, which may be final or interim.
    async def _handle_turn(self, data, on_transcript):
        is_final = data.get("end_of_turn", False)

        transcript = (
            data.get("transcript") or data.get("text") or ""
        ).strip()

        if not transcript:
            if is_final:
                logger.info("%s [AssemblyAI] Empty final Turn received", self.log_prefix)
            else:
                logger.debug("[AssemblyAI] Turn contained no transcript. end_of_turn=%s", is_final)
            return

        if not is_final:
            # Save the latest recognised text for fallback.
            self._last_partial = transcript
            self._last_partial_ts = time.monotonic()

            logger.debug(
                "[AssemblyAI] Interim Turn stored: %s",
                transcript,
            )
            on_transcript(transcript, False)
            return

        logger.info(
            "[AssemblyAI] Final Turn received: %s",
            transcript,
        )

        turn_is_formatted = data.get("turn_is_formatted", False)

        if turn_is_formatted:
            await self._handle_formatted_turn(
                transcript,
                on_transcript,
            )
        else:
            await self._handle_unformatted_turn(
                transcript,
                on_transcript,
            )

    async def _handle_formatted_turn(
        self,
        transcript: str,
        on_transcript: TranscriptCallback,
    ) -> None:
        """Emit a formatted final transcript immediately."""
        pending_task = self._pending_unformatted_task
        if (pending_task and not pending_task.done()):
            pending_task.cancel()
            await asyncio.gather(
                pending_task,
                return_exceptions=True,
            )
            self._pending_unformatted_task = None

            logger.debug(
                "%s [AssemblyAI] Cancelled pending unformatted "
                "transcript because formatted transcript arrived",
                self.log_prefix,
            )

        self._pending_unformatted = ""
        self._last_partial = ""

        logger.info(
            "%s [AssemblyAI] Final formatted transcript: %s",
            self.log_prefix,
            transcript,
        )
        logger.info("[STT] Final transcript source: handle_formatted_turn")
        self._emit_final(transcript, on_transcript)

    async def _handle_unformatted_turn(
        self,
        transcript: str,
        on_transcript: TranscriptCallback,
    ) -> None:
        """
        Temporarily hold an unformatted final transcript.

        AssemblyAI may send a formatted version shortly afterwards.
        VoiceStax waits before emitting the unformatted version.
        """

        self._pending_unformatted = transcript

        if (
            self._pending_unformatted_task
            and not self._pending_unformatted_task.done()
        ):
            self._pending_unformatted_task.cancel()

        self._pending_unformatted_task = asyncio.create_task(
            self._emit_if_no_formatted(
                transcript=transcript,
                on_transcript=on_transcript,
            )
        )

        logger.debug(
            "%s [AssemblyAI] Holding unformatted final transcript "
            "for %sms: %s",
            self.log_prefix,
            self.formatted_transcript_wait_ms,
            transcript,
        )
   
    async def force_end_turn(
        self,
        fallback_callback: Optional[TranscriptCallback] = None,
    ) -> bool:
        """
        Send ForceEndpoint to AssemblyAI.

        Returns True when the endpoint request was sent,
        or False when the provider is not connected.
        """

        async with self._force_endpoint_lock:
            if self._ws is None or not self.is_streaming:
                logger.warning(
                    "%s [AssemblyAI] ForceEndpoint not sent: "
                    "WebSocket is not ready",
                    self.log_prefix,
                )
                return False

            try:
                seq = self._final_seq
                await self._ws.send(
                    json.dumps({"type": "ForceEndpoint"})
                )

                logger.info(
                    "%s [AssemblyAI] ForceEndpoint sent",
                    self.log_prefix,
                )
                cb = fallback_callback or self._on_transcript
                if cb is not None and self.final_fallback_timeout_s > 0:
                    task = asyncio.create_task(
                        self._fallback_after(seq, cb, self.final_fallback_timeout_s)
                    )
                    self._fallback_tasks.add(task)
                    task.add_done_callback(self._fallback_tasks.discard)
                return True

            except websockets.exceptions.ConnectionClosed as exc:
                logger.error(
                    "%s [AssemblyAI] ForceEndpoint failed: "
                    "WebSocket is closed: %s",
                    self.log_prefix,
                    exc,
                )
                raise STTConnectionError(
                    f"AssemblyAI WebSocket closed during force_end_turn: {exc}"
                ) from exc

            except Exception as exc:
                logger.exception(
                    "%s [AssemblyAI] ForceEndpoint failed",
                    self.log_prefix,
                )
                raise STTStreamingError(
                    f"AssemblyAI force_end_turn failed: {exc}"
                ) from exc

    async def _emit_if_no_formatted(
        self,
        transcript: str,
        on_transcript: TranscriptCallback,
    ) -> None:
        """
        Emit an unformatted transcript if a formatted transcript
        does not arrive within the configured waiting period.
        """

        try:
            await asyncio.sleep(
                self.formatted_transcript_wait_ms / 1000
            )

            if self._pending_unformatted != transcript:
                logger.debug(
                    "%s [AssemblyAI] Skipping stale unformatted transcript",
                    self.log_prefix,
                )
                return

            self._pending_unformatted = ""
            self._last_partial = ""

            logger.info(
                "%s [AssemblyAI] No formatted transcript arrived "
                "within %sms; emitting unformatted transcript: %s",
                self.log_prefix,
                self.formatted_transcript_wait_ms,
                transcript,
            )
            logger.info("[STT] Final transcript source: emit_if_no_formatted")
            self._emit_final(transcript, on_transcript)

        except asyncio.CancelledError:
            logger.debug(
                "%s [AssemblyAI] Pending unformatted transcript "
                "task cancelled",
                self.log_prefix,
            )
            raise