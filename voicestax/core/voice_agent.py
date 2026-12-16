"""
Voice Agent Core Orchestration

Responsibilities:
- Orchestrates the full voice pipeline: STT -> LLM -> TTS.
- Supports true barge-in by cancelling in-flight TTS.
- Handles high-confidence local intents such as explicit goodbye.
- Uses the LLM for context-dependent intent detection.
- Delegates audio streaming to AudioManager.
- Tracks session state and conversation lifecycle.
"""

import asyncio
import time
from fastapi import WebSocket
from voicestax.schemas.llm_schemas import LLMResponse
from voicestax.session.barge_in import BargeInManager
from voicestax.session.voice_session import MAX_CONSECUTIVE_FAILURES, SessionData
from voicestax.utils.exceptions import (
    LLMPermanentError,
    ProviderPermanentError,
    TTSPermanentError,
    SessionError,
    TTSError,
    WebSocketError,
)
from voicestax.utils.speech_stream import SpeechSink
from voicestax.utils.fallback_audio import bundled_clip_path, load_pcm_clip
from voicestax.utils.text_processing import detect_local_intent,prepare_text_for_tts
from voicestax.utils.logger import logger


class VoiceAgent:
    """Orchestrates a real-time VoiceStax session."""

    DEFAULT_ERROR_RESPONSE = (
        "Sorry, I encountered an error. Please try again."
    )

    DEFAULT_GOODBYE_RESPONSE = (
        "Thank you for contacting us. Goodbye!"
    )

    DEFAULT_HANDOFF_RESPONSE = (
        "I will connect you with a human agent."
    )

    def __init__(
        self,
        session: SessionData,
        audio_manager,
        chat_engine
    ):
        self.session = session
        self.audio_manager = audio_manager
        self.chat_engine = chat_engine

        self._session_ended = False

        # The task currently streaming TTS audio.
        #
        # This task is intentionally not protected by the LLM processing lock.
        # Barge-in must be able to cancel TTS immediately.
        self._tts_task: asyncio.Task | None = None

        # User text of the LLM turn currently in flight (None between turns).
        # Used to merge a split utterance whose reply was cancelled unheard.
        self._inflight_user_text: str | None = None

        self.barge_manager = BargeInManager(session)

        # Validate that the session has the providers required for a voice turn.
        if not self.session.stt_provider:
                    raise SessionError(
                        "Session must have STT provider configured"
                    )
        
        if not self.session.llm_provider:
            raise SessionError(
                "Session must have LLM provider configured"
            )

        logger.debug(
            "%s [VoiceAgent] Initialized",
            self.session.log_prefix(),
        )

    @property
    def session_ended(self) -> bool:
        """Return whether the agent has requested session termination."""
        return self._session_ended

    # Reset the session-ended flag when reusing the agent/session.
    def reset_session_ended(self) -> None:
        """Reset the terminal flag when reusing the agent/session."""
        self._session_ended = False

        logger.debug(
            "%s [VoiceAgent] Session-ended flag reset",
            self.session.log_prefix(),
        )
    
    async def handle_user_message(self, text: str, websocket: WebSocket) -> None:
        try:
            await self._handle_user_message(text, websocket)
        except Exception:
            logger.exception("%s [VoiceAgent] Turn failed", self.session.log_prefix())
            # Only go back to "listening" if no audio is still playing.
            task = self._tts_task
            if (task is None or task.done()) and not self.session.cancel_event.is_set():
                self.session.set_state("listening")
        finally:
            self._inflight_user_text = None

    # Handle a single user transcript, including barge-in, local intents, LLM call, and TTS streaming.
    async def _handle_user_message(
        self,
        text: str,
        websocket: WebSocket,
    ) -> None:
        """
        Handle one final STT transcript.

        Processing order:

        1. Log the final user transcript.
        2. Handle barge-in state and cancel active TTS if required.
        3. Check high-confidence local intents.
        4. Otherwise call the LLM under the processing lock.
        5. Stream the response through TTS outside the lock.
        6. Apply terminal actions such as ending the session or handoff.
        """

        if not text or not text.strip():
            logger.debug(
                "%s [VoiceAgent] Ignoring empty user transcript",
                self.session.log_prefix(),
            )
            return

        text = text.strip()

        logger.info(
            "%s User: %s",
            self.session.log_prefix(),
            text[:100],
        )
               
        if self.barge_manager.is_noise_while_speaking(text):
            logger.info("%s [VoiceAgent] Dropping noise transcript while speaking: %r",
                        self.session.log_prefix(), text)
            return

        # ---------------------------------------------------------------
        # STEP 1: Handle barge-in before acquiring the processing lock.
        #
        # TTS cancellation must remain independent of the LLM lock.
        # Otherwise, a barge-in could wait for a slow LLM request to finish.
        # ---------------------------------------------------------------
        interrupted = self.barge_manager.handle_user_input(text)

        if interrupted:
            # Cancel the active TTS task and notify the frontend to clear audio.
            await self._cancel_tts(websocket)
        elif self.session.was_interrupted:
            logger.debug(
                "%s [VoiceAgent] Existing interruption flag detected; "
                "cancelling active TTS",
                self.session.log_prefix(),
            )
            await self._cancel_tts(websocket, reason="interruption-flag")
            interrupted = True

        self.session.was_interrupted = False

        if interrupted:
            logger.info(
                "%s [VoiceAgent] Barge-in handled; "
                "processing transcript as a new user turn",
                self.session.log_prefix(),
            )

        # ---------------------------------------------------------------
        # STEP 1b: Merge a split utterance.
        #
        # If the previous reply was cancelled before any of its audio was
        # played, the user never heard it, so this final is a continuation
        # of the same utterance (VAD ended the turn on a mid-speech pause).
        # Join both halves into one user turn and drop the cancelled turn
        # from history.
        # ---------------------------------------------------------------
        text = self._merge_continuation(text)

        # ---------------------------------------------------------------
        # STEP 2: Handle high-confidence local intents.
        #
        # Explicit goodbye phrases and human handoff do not need an LLM call. This reduces
        # latency and avoids relying on valid JSON for session termination.
        #
        # Ambiguous phrases such as "I am done" or "that's it" are not
        # handled here; they are sent to the LLM because context matters.
        # ---------------------------------------------------------------
        settings = self.session.settings
        local_intent = detect_local_intent(
            text,
            settings.end_conversation_phrases,
            settings.human_handoff_phrases,
        )

        if local_intent is not None:
            logger.info(
                "%s [VoiceAgent] Local intent detected: %s",
                self.session.log_prefix(),
                local_intent,
            )
            
            # Goodbye phrases detected in user text
            if local_intent == "end_conversation":
                await self._handle_terminal_response(
                    websocket=websocket,
                    intent="end_conversation",
                    response=self.DEFAULT_GOODBYE_RESPONSE,
                )
                return

            # Human handoff phrases detected in user text
            if local_intent == "human_handoff":
                await self._handle_terminal_response(
                    websocket=websocket,
                    intent="human_handoff",
                    response=self.DEFAULT_HANDOFF_RESPONSE,
                )
                return

        # ---------------------------------------------------------------
        # STEP 3: Call the LLM.
        #
        # The processing lock protects the LLM turn only.
        # TTS is deliberately executed after releasing this lock.
        # ---------------------------------------------------------------
        
        intent = "conversation"
        response = self.DEFAULT_ERROR_RESPONSE
        llm_succeeded = False

        sink = SpeechSink(asyncio.get_running_loop(), transform=prepare_text_for_tts)
        speak_task = None
        timed_out = False 
        llm_error = None
        permanent_error = None

        async with self.session.processing_lock:
            self.session.set_state("processing")
            self.session.cancel_event.clear()     # must come BEFORE the speak task starts
            self.session.reply_audio_sent = False
            self.session.reply_start_speech_segment = -1
            self._inflight_user_text = text

            speak_task = asyncio.create_task(
                self.audio_manager.stream_text_from_queue(
                    websocket,
                    sink.queue,
                    self.session,
                    on_start=lambda: self.session.set_state("speaking"),
                )
            )
            self._tts_task = speak_task           # so _cancel_tts can cancel it

            try:
                result: LLMResponse = await asyncio.wait_for(
                    self.chat_engine.get_intent_and_response(
                        user_text=text,
                        session=self.session,
                        speech=sink,
                    ),
                    timeout=self.session.settings.llm_timeout_seconds,
                )
                intent = result.intent
                response = prepare_text_for_tts(result.response)
                llm_succeeded = True
                logger.info("%s [VoiceAgent] Intent=%s", self.session.log_prefix(), intent)

            except asyncio.TimeoutError:
                timed_out = True   
                self.session.cancel_event.set()
                logger.error("%s [VoiceAgent] LLM request timed out after %.2f seconds",
                             self.session.log_prefix(),
                             self.session.settings.llm_timeout_seconds)
            except ProviderPermanentError as exc:
                permanent_error = exc             # reported once the lock is released
            except Exception as exc:
                llm_error = exc
                logger.error("%s [VoiceAgent] LLM request failed: %s: %s",
                             self.session.log_prefix(), type(exc).__name__, exc)
            finally:
                sink.close()                      # safety net; ChatEngine also closes it

        # Count temporary failures; one caused by a barge-in does not count.
        if llm_succeeded:
            self.session.llm_failures = 0
        elif timed_out or (llm_error and not self.session.cancel_event.is_set()):
            self.session.llm_failures += 1
            if self.session.llm_failures >= MAX_CONSECUTIVE_FAILURES:
                permanent_error = LLMPermanentError(
                    "repeated_failures", str(llm_error or "timed out")[:200]
                )

        if permanent_error is not None:
            await self._await_speech(websocket, speak_task)   # nothing queued; just finish
            if not self._session_ended:
                await self.report_permanent_failure(websocket, permanent_error)
            return

        # Show the reply text now; its audio is already playing.
        if timed_out or not self.session.cancel_event.is_set():
            try:
                await websocket.send_json({
                    "type": "transcript",
                    "speaker": "assistant",
                    "text": response,
                })
            except Exception as exc:
                raise WebSocketError(f"Failed to send assistant transcript: {exc}") from exc

        if not llm_succeeded:
            logger.warning("%s [VoiceAgent] Sending fallback response after LLM failure",
                           self.session.log_prefix())

        # Now wait for the audio to finish playing.
        await self._await_speech(websocket, speak_task)

        if self._session_ended:                   # a provider failed permanently
            return

        if timed_out:
            await asyncio.sleep(0.1)
            self.session.cancel_event.clear()
        elif self.session.cancel_event.is_set():
            logger.info("%s [VoiceAgent] Turn cancelled; nothing more to say",
                        self.session.log_prefix())
            return
            
        # ---------------------------------------------------------------
        # STEP 5: Apply intent-specific behavior.
        # ---------------------------------------------------------------
        already_spoken = sink.pushed
        if intent in ("end_conversation", "human_handoff"):
            await self._handle_terminal_response(
                websocket=websocket,
                intent=intent,
                response=response,
                transcript_already_sent=True,
                speak=not already_spoken,
            )
            return
        
        # LLM failed or produced nothing speakable
        if not already_spoken:                    
            self.session.set_state("speaking")
            await self._stream_and_track(websocket=websocket, text=response)

        self.session.set_state("listening")
    
    # Handle terminal responses such as ending the session or human handoff.
    async def _handle_terminal_response(
        self,
        websocket: WebSocket,
        intent: str,
        response: str,
        transcript_already_sent: bool = False,
        speak: bool = True
    ) -> None:

        # Local intents have not sent the assistant transcript yet.
        # LLM-generated terminal responses are already sent by handle_user_message(),
        # so their transcript is skipped here to avoid sending it twice.
        if not transcript_already_sent:
            try:
                await websocket.send_json(
                    {
                        "type": "transcript",
                        "speaker": "assistant",
                        "text": response,
                    }
                )
            except Exception as exc:
                raise WebSocketError(
                    f"Failed to send terminal assistant transcript: {exc}"
                ) from exc
        
        #After response is sent to frontend the state is in assistant speaking mode
        if speak:
            # A barge-in on the previous reply leaves cancel_event set. The LLM
            # path clears it before speaking; local intents (e.g. "Goodbye") do
            # not pass through there, so clear it here or the goodbye is cut off.
            self.session.cancel_event.clear()
            self.session.set_state("speaking")
            logger.info(
                "%s [VoiceAgent] Speaking terminal response: intent=%s",
                self.session.log_prefix(),
                intent,
            )

            await self._stream_and_track(
                websocket=websocket,
                text=response,
            )

        if intent == "end_conversation":
            try:
                await websocket.send_json(
                    {
                        "type": "session_ended",
                    }
                )
            except Exception as exc:
                raise WebSocketError(
                    f"Failed to send session-ended status: {exc}"
                ) from exc

            logger.info(
                "%s [VoiceAgent] Conversation ended",
                self.session.log_prefix(),
            )

        elif intent == "human_handoff":
            try:
                await websocket.send_json(
                    {
                        "type": "human_handoff",
                    }
                )
            except Exception as exc:
                raise WebSocketError(
                    f"Failed to send human-handoff event: {exc}"
                ) from exc

            logger.info(
                "%s [VoiceAgent] Human handoff requested",
                self.session.log_prefix(),
            )

        self._session_ended = True
    
    # Handles user inactivity by speaking a short prompt without ending the session.
    async def speak_idle_prompt(self, websocket: WebSocket, text: str) -> None:
        """Speak a short 'are you still there?' prompt without ending the session."""
        if self.session.state != "listening":
            return
        async with self.session.processing_lock:
            if self.session.state != "listening":   # a user turn started meanwhile
                return
            self.session.cancel_event.clear()
            await websocket.send_json({
                "type": "transcript",
                "speaker": "assistant",
                "text": text,
            })
            self.session.set_state("speaking")
        await self._stream_and_track(websocket=websocket, text=text)
        if self.session.state == "speaking":         # not barged in
            self.session.set_state("listening")    
        
    
    # Handles the streaming of TTS audio and tracks the task.
    async def _stream_and_track(
        self,
        websocket: WebSocket,
        text: str,
    ) -> None:
        tts_task = asyncio.create_task(
            self.audio_manager.stream_text(
                websocket=websocket,
                text=text,
                session=self.session,
            )
        )

        self._tts_task = tts_task

        logger.debug(
            "%s [VoiceAgent] TTS task started",
            self.session.log_prefix(),
        )

        try:
            await tts_task

        except asyncio.CancelledError:
            logger.info(
                "%s [VoiceAgent] TTS task cancelled",
                self.session.log_prefix(),
            )
            raise

        except ProviderPermanentError as exc:
            await self.report_permanent_failure(websocket, exc)

        except TTSError as exc:
            await self._handle_tts_failure(websocket, exc)

        finally:
            if self._tts_task is tts_task:
                self._tts_task = None

            logger.debug(
                "%s [VoiceAgent] TTS task finished",
                self.session.log_prefix(),
            )
    
    # User-facing text for a permanent provider failure, per capability.
    PERMANENT_FAILURE_MESSAGES = {
        "tts": "Voice output is unavailable ({reason}). The session has ended.",
        "stt": "Speech recognition is unavailable ({reason}). The session has ended.",
        "llm": "The assistant is unavailable ({reason}). The session has ended.",
    }

    async def report_permanent_failure(
        self, websocket: WebSocket, exc: ProviderPermanentError
    ) -> None:
        """Tell the client a provider failed for good and mark the session as ended.

        The caller (the session loop) sees session_ended and cleans up: STT is
        stopped, the session is reset and session_ended is sent.
        """
        logger.error(
            "%s [VoiceAgent] %s provider failed permanently (reason=%s); ending session: %s",
            self.session.log_prefix(),
            exc.capability.upper(),
            exc.reason,
            exc.detail,
        )
        template = self.PERMANENT_FAILURE_MESSAGES.get(
            exc.capability, "A required service is unavailable ({reason}). The session has ended."
        )
        try:
            await websocket.send_json({
                "type": "fatal_error",
                "capability": exc.capability,
                "reason": exc.reason,
                "message": template.format(reason=exc.reason.replace("_", " ")),
            })
        except Exception as send_exc:
            logger.warning("%s [VoiceAgent] Failed to send fatal_error event: %s",
                           self.session.log_prefix(), send_exc)
        if exc.capability == "tts":
            await self._play_failure_clip(websocket)
        else:
            await self._speak_apology(websocket)
        self._session_ended = True

    async def _speak_apology(self, websocket: WebSocket) -> None:
        """Say goodbye with TTS; fall back to the pre-recorded clip if TTS fails too.

        The session state is deliberately not set to "speaking", so speech over
        the apology does not cancel it.
        """
        prefix = self.session.log_prefix()
        message = self.session.settings.provider_failure_message
        try:
            await websocket.send_json(
                {"type": "transcript", "speaker": "assistant", "text": message}
            )
            self.session.cancel_event.clear()
            await self.audio_manager.stream_text(
                websocket, prepare_text_for_tts(message), self.session
            )
        except TTSError as tts_exc:
            logger.error("%s [VoiceAgent] TTS failed for the apology too: %s", prefix, tts_exc)
            await self._play_failure_clip(websocket)
        except Exception as exc:
            logger.warning("%s [VoiceAgent] Failed to deliver the apology: %s", prefix, exc)

    async def _play_failure_clip(self, websocket: WebSocket) -> None:
        """Play the pre-recorded 'voice unavailable' clip (no TTS call needed)."""
        prefix = self.session.log_prefix()
        rate = self.audio_manager.output_sample_rate()
        if rate is None:
            logger.warning("%s [VoiceAgent] TTS output is not PCM; skipping failure clip", prefix)
            return
        settings = self.session.settings
        path = settings.tts_failure_audio or str(bundled_clip_path(settings.language))
        pcm = load_pcm_clip(path, rate)
        if not pcm:
            return
        try:
            await self.audio_manager.play_pcm_clip(websocket, self.session, pcm)
            logger.info("%s [VoiceAgent] Played failure clip %s (%.2f s)",
                        prefix, path, len(pcm) / (2 * rate))
        except Exception as play_exc:
            logger.warning("%s [VoiceAgent] Failed to play failure clip: %s", prefix, play_exc)

    async def _handle_tts_failure(self, websocket: WebSocket, exc: TTSError) -> None:
        """A temporary TTS failure: tell the client, or give up if it keeps failing."""
        prefix = self.session.log_prefix()
        logger.error("%s [VoiceAgent] TTS failed: %s", prefix, exc)

        self.session.tts_failures += 1
        if self.session.tts_failures >= MAX_CONSECUTIVE_FAILURES:
            await self.report_permanent_failure(
                websocket, TTSPermanentError("repeated_failures", str(exc)[:200])
            )
            return

        try:
            await websocket.send_json({
                "type": "tts_error",
                "message": "I'm sorry, I'm having trouble speaking right now. Please try again.",
                "response_id": self.session.current_response_id,
            })
        except Exception as send_exc:
            logger.warning("%s [VoiceAgent] Failed to send TTS error event: %s",
                           prefix, send_exc)

    async def _await_speech(self, websocket: WebSocket, speak_task) -> None:
        """Wait for the streamed answer to finish playing."""
        if speak_task is None:
            return
        try:
            await speak_task
        except asyncio.CancelledError:
            logger.info("%s [VoiceAgent] Speaking task cancelled", self.session.log_prefix())
            raise
        except ProviderPermanentError as exc:
            await self.report_permanent_failure(websocket, exc)
        except TTSError as exc:
            await self._handle_tts_failure(websocket, exc)
        finally:
            if self._tts_task is speak_task:
                self._tts_task = None
       
    def _merge_continuation(self, text: str) -> str:
        """
        Join this final onto the user text of a reply that was cancelled
        before any audio played, and remove that cancelled turn from history.

        Finals are processed one at a time, so the cancelled turn's LLM call
        has finished and the history is settled when this runs.
        """
        prev = self.session.merge_candidate_text
        cancelled_at = self.session.merge_candidate_time
        self.session.merge_candidate_text = None
        self.session.merge_candidate_time = 0.0

        if not prev:
            return text

        window = getattr(self.session.settings, "merge_continuation_window_s", 10.0)
        age = time.monotonic() - cancelled_at
        if age > window:
            logger.info(
                "%s [VoiceAgent] Not merging: final arrived %.1fs after the "
                "cancel (window %.1fs)",
                self.session.log_prefix(), age, window,
            )
            return text

        # Remove the cancelled turn: [user(prev), assistant] if the LLM had
        # finished, or just [user(prev)] if it had not been popped already.
        history = self.session.conversation_history
        if (
            len(history) >= 2
            and history[-1].get("role") == "assistant"
            and history[-2].get("role") == "user"
            and history[-2].get("content") == prev
        ):
            del history[-2:]
            removed = 2
        elif history and history[-1].get("role") == "user" and history[-1].get("content") == prev:
            history.pop()
            removed = 1
        else:
            removed = 0

        merged = f"{prev} {text}".strip()
        logger.info(
            "%s [VoiceAgent] Merged split utterance (%.1fs after cancel, "
            "removed %d history message(s)): %r",
            self.session.log_prefix(), age, removed, merged[:200],
        )
        return merged

    # Handles the cancellation of active TTS during barge-in.
    async def _cancel_tts(
        self,
        websocket: WebSocket,
        send_stop_audio: bool = True,
        reason: str = "barge-in",
    ) -> None:
        """
        Cancel active TTS immediately during barge-in.

        Steps:
        1. Mark the session as interrupted.
        2. Cancel the currently tracked TTS task.
        3. Wait briefly for task cleanup.
        4. Ask the frontend to clear buffered audio.
        """
        
        logger.info(
            "%s [VoiceAgent] Cancelling TTS (reason=%s)",
            self.session.log_prefix(),
            reason,
        )

        # If an LLM turn is in flight and the user was not reacting to its reply
        # (none of it played yet, or the cancel comes from the same VAD speech
        # segment that was already running when its audio started), the user was
        # still finishing their sentence: remember its text so the next final
        # can be merged into the same user turn.
        same_segment = (
            self.session.reply_start_speech_segment >= 0
            and self.session.reply_start_speech_segment == self.session.user_speech_segment
        )
        if self._inflight_user_text and (
            not self.session.reply_audio_sent or same_segment
        ):
            self.session.merge_candidate_text = self._inflight_user_text
            self.session.merge_candidate_time = time.monotonic()
            logger.info(
                "%s [VoiceAgent] Reply cancelled while the user was still speaking "
                "(audio_sent=%s, same_speech_segment=%s); "
                "next final will be merged with: %r",
                self.session.log_prefix(),
                self.session.reply_audio_sent,
                same_segment,
                self._inflight_user_text[:100],
            )

        # Signal cancellation to AudioManager and any other active pipeline
        # component that checks the session interruption state.
        self.session.trigger_barge_in()

        current_tts_task = self._tts_task
        
        # Check if there is an active TTS task and if so cancel it
        if current_tts_task is not None and not current_tts_task.done():
            logger.debug(
                "%s [VoiceAgent] Cancelling active TTS task",
                self.session.log_prefix(),
            )

            current_tts_task.cancel()

            try:
                # Wait briefly for cancelled task to actually finish 
                await asyncio.wait_for(
                    asyncio.shield(current_tts_task),
                    timeout=0.5,
                )

            except asyncio.CancelledError:
                logger.debug(
                    "%s [VoiceAgent] TTS cancellation acknowledged",
                    self.session.log_prefix(),
                )

            except asyncio.TimeoutError:
                logger.warning(
                    "%s [VoiceAgent] TTS task did not finish within "
                    "cancellation timeout",
                    self.session.log_prefix(),
                )

            except Exception as exc:
                logger.warning(
                    "%s [VoiceAgent] Error while cancelling TTS task: %s",
                    self.session.log_prefix(),
                    exc,
                )

        # Verify the task instance and clear it.
        # if self._tts_task is current_tts_task:
        #     self._tts_task = None

        # Immediately stop playback and clear browser-side audio buffers.
        if send_stop_audio:
            try:
                await websocket.send_json(
                    {
                        "type": "clear_audio",
                    }
                )

                logger.info(
                    "%s [VoiceAgent] Sent clear_audio to frontend",
                    self.session.log_prefix(),
                )

            except Exception as exc:
                logger.warning(
                    "%s [VoiceAgent] Failed to send clear_audio: %s",
                    self.session.log_prefix(),
                    exc,
                )

        logger.info(
            "%s [VoiceAgent] TTS cancellation complete",
            self.session.log_prefix(),
        )