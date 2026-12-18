# WebSocket routes for the voice assistant.
# This file manages real-time chat connections, initializes speech and language providers,
# streams audio/text between the client and the agent, and maintains session state.

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState
import asyncio
import inspect
import json
import math
import struct
import time
import re
import numpy as np
from collections import deque
from collections.abc import Mapping
from voicestax.session.voice_session import SessionData
from voicestax.core.voice_agent import VoiceAgent
from voicestax.core.chat_engine import ChatEngine
from voicestax.core.audio_manager import AudioManager
from voicestax.core.vad_manager import VADManager
from voicestax.config.settings import VoiceSettings  
from voicestax.providers.stt.factory import get_stt_provider
from voicestax.providers.tts.factory import get_tts_provider
from voicestax.providers.llm.factory import get_llm_provider
from voicestax.providers.vad.factory import get_vad_provider
from voicestax.core.provider_validation import ensure_all_valid
from voicestax.utils.audio_gate import UtteranceAudioGate
from voicestax.utils.echo_filter import (
    user_words, words_of, strip_echo_prefix, is_interrupt_only, is_restatement,
    INTERRUPT_WORDS, FILLERS,
)
from voicestax.utils.exceptions import ProviderInitializationError, ProviderPermanentError, WebSocketError, WebSocketConnectionError,TTSError, STTConnectionError, STTPermanentError,ConfigurationError
from voicestax.session.voice_session import MAX_CONSECUTIVE_FAILURES
from voicestax.utils.logger import logger

_UNFINISHED = {"uh", "um", "umm", "uhh", "er", "hmm", "and", "or", "but", "so",
               "because", "if", "like", "the", "a", "an", "to", "of", "with",
               "that", "which", "maybe", "actually", "about"}

def _looks_unfinished(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    if t.endswith((",", "—", "-", "...", "…")):
        return True
    if t.endswith((".", "?", "!")):
        return False
    words = re.sub(r"[^a-z' ]+", " ", t).split()
    return bool(words) and words[-1] in _UNFINISHED

def _looks_cut_off(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and not t.endswith((".", "?", "!", "…", '"', "”"))

# A slow or hung authenticate function must not hold a connection open forever.
AUTH_TIMEOUT_S = 5.0


async def _authenticate(authenticate, websocket: WebSocket):
    """Run the host's authenticate function. Returns (accepted, caller_details).

    Fails closed: an exception, a timeout, or any result other than True or a
    dict rejects the connection. Nothing from the connection (token, cookies,
    query string) or from the returned details is logged.
    """
    if authenticate is None:
        return True, None
    try:
        async def run():
            # A normal function runs in a worker thread so a slow database or
            # network call cannot stall other sessions; an async one only creates
            # its coroutine there and is awaited here.
            result = await asyncio.to_thread(authenticate, websocket)
            if inspect.isawaitable(result):
                result = await result
            return result

        result = await asyncio.wait_for(run(), timeout=AUTH_TIMEOUT_S)
    except asyncio.TimeoutError:
        logger.warning("[AUTH] Rejected: authenticate took longer than %.1f s", AUTH_TIMEOUT_S)
        return False, None
    except Exception as exc:
        logger.warning("[AUTH] Rejected: authenticate raised %s", type(exc).__name__)
        return False, None

    if result is True:
        logger.info("[AUTH] Accepted (no caller details)")
        return True, None
    if isinstance(result, Mapping):
        caller = dict(result)
        logger.info("[AUTH] Accepted (caller details: %s)", ", ".join(map(str, caller)) or "none")
        return True, caller
    if result in (False, None):
        logger.info("[AUTH] Rejected: authenticate refused the connection")
    else:
        logger.warning("[AUTH] Rejected: authenticate returned %s; expected True, False or a dict",
                       type(result).__name__)
    return False, None


# Creates the WebSocket router for the voice chat endpoint.
def create_router(settings: VoiceSettings, custom_llm_provider=None,
                  authenticate=None) -> APIRouter:
    """
    `authenticate` is an optional function (normal or async) the host application
    supplies. It receives the WebSocket before the connection is accepted and
    returns True or a dict of caller details to accept, or False or None to refuse.
    A dict is kept on the session as `session.caller`. It only says who is calling;
    what that caller may do stays with the host application.
    Returns a configured APIRouter with the given settings baked in.
    Called once by create_voice_app() — settings are captured via closure.
    """
    router = APIRouter()

    if authenticate is None:
        logger.warning("[AUTH] No authenticate function was given: /ws/chat accepts "
                       "any client and every connection can use your provider credits")

    # ── WebSocket endpoint for real-time voice chat ─────────────────────────────
    @router.websocket("/ws/chat")
    async def websocket_endpoint(websocket: WebSocket):
        # Authenticate before accepting: a refused client gets an HTTP 403 and no
        # session, STT, LLM or TTS provider is created for it.
        accepted, caller = await _authenticate(authenticate, websocket)
        if not accepted:
            await websocket.close(code=1008)
            return

        try:
            await websocket.accept()
            logger.info("✅ WebSocket connected")
        except Exception as e:
            raise WebSocketConnectionError(f"Failed to establish WebSocket connection: {e}") from e

        # Initialize session state and providers
        session = SessionData(settings=settings)
        session.caller = caller
        log_prefix=session.log_prefix()
        logger.info("%s Session started", log_prefix)

        agent = None
        conversation_started = False
        session_stopping = False

        first_speaker = settings.first_speaker or "assistant"
        # Determine the greeting message based on the first speaker configuration
        greeting_message = (
            settings.initial_message if first_speaker == "assistant" else None
        )

        early_audio_buffer = []
        stt_accepting = False

        try:
            settings.validate_providers()
            # Initialize providers based on settings
            stt_provider = get_stt_provider(
                provider_name=settings.stt_provider,
                api_key=settings.get_api_key("stt"),
                validate=False,
                log_prefix=log_prefix,
                **settings.stt_config
            )
            logger.info("%s STT initialized", log_prefix)

            llm_provider = custom_llm_provider or get_llm_provider(
                provider_name=settings.llm_provider,
                api_key=settings.get_api_key("llm"),
                validate=False,
                log_prefix=log_prefix,
                **settings.llm_config,
            )
            logger.info("%s LLM initialized", log_prefix)

            tts_provider = get_tts_provider(
                provider_name=settings.tts_provider,
                api_key=settings.get_api_key("tts"),
                validate=False,
                log_prefix=log_prefix,
                **settings.tts_config,
            )
            logger.info("%s TTS initialized", log_prefix)
 
            # Add the providers to the session for later use
            session.stt_provider = stt_provider
            session.llm_provider = llm_provider

            audio_manager = AudioManager(
                tts_client=tts_provider,
                stt_client=stt_provider
            )
            logger.info("%s Audio manager initialized", log_prefix)
            
            # Add the audio manager and voice configuration to the session
            session.tts_provider = audio_manager
            
            # Warm up the providers to reduce latency on the first request
            # Returns a permanent failure found by a warm-up, or None.
            async def _warm_providers():
                loop = asyncio.get_running_loop()
                tasks = []
                providers = [llm_provider]
                if settings.stt_warmup:
                    providers.append(stt_provider)
                if settings.tts_warmup:
                    providers.append(tts_provider)
                for p in providers:
                    fn = getattr(p, "warmup", None)   # custom providers may not have it
                    if callable(fn):
                        tasks.append(loop.run_in_executor(None, fn))
                results = await asyncio.gather(*tasks, return_exceptions=True)
                return next(
                    (r for r in results if isinstance(r, ProviderPermanentError)), None
                )

            warmup_task = asyncio.create_task(_warm_providers())
            
            def _start_validation() -> asyncio.Task:
                items = [
                    (stt_provider, "STT", settings.get_api_key("stt")),
                    (tts_provider, "TTS", settings.get_api_key("tts")),
                ]
                if custom_llm_provider is None:
                    items.insert(0, (llm_provider, "LLM", settings.get_api_key("llm")))
                t = asyncio.create_task(ensure_all_valid(items))
                t.add_done_callback(lambda f: f.cancelled() or f.exception())
                return t

            validation_task = _start_validation()

            # Initialize the voice agent with the session, audio manager, and chat engine
            agent = VoiceAgent(
                session=session,
                audio_manager=audio_manager,
                chat_engine=ChatEngine(llm_provider)
            )
            
            logger.info(
                "%s Voice session initialized successfully",
                log_prefix,
            )

            # Initialize VAD
            vad = get_vad_provider(
                provider_name=settings.vad_provider,
                log_prefix=log_prefix,
                **settings.vad_config,
            )
            
            vad_sample_rate = vad.sample_rate
            frame_duration_ms = vad.frame_duration_ms
            
            #Calculate framesize based on sample rate,frame duration for PCM 16 (2 bytes per sample)
            FRAME_SIZE = (
                vad_sample_rate
                * frame_duration_ms
                // 1000
                * 2
            )
            
            logger.info(
                "%s VAD frame size: %d bytes (%d ms @ %d Hz)",
                log_prefix,
                FRAME_SIZE,
                frame_duration_ms,
                vad_sample_rate,
            )

            #Stores raw PCM until there is enough data for one VAD frame (640 bytes).
            vad_buffer = bytearray()
            #Stores speech frames that will be sent to stt.
            stt_send_buffer = bytearray()
            audio_gate = UtteranceAudioGate()
            
            barge_in_confirmed = False
            ducked = False                       # playback volume currently reduced
            duck_restore_task = None
            restored_words: set = set()          # (tts_generation, word) already judged "not enough"
            last_cancelled_generation = -1
            ECHO_TAIL_S = 4.0                    # keep filtering echo this long after a reply ends
            DUCK_DECISION_S = 1.2                # one non-echo word and no second word by now -> restore
            
            # Initialize the VADManager with the configured thresholds and durations
            vad_manager = VADManager(
                silence_threshold_ms=settings.vad_silence_threshold_ms, 
                frame_duration_ms=frame_duration_ms,
                max_utterance_ms=settings.vad_max_utterance_ms  
            )
            
            try:
                # Send a system_ready message to the frontend to indicate that the system is ready for interaction
                await websocket.send_json({"type": "system_ready"})
            except Exception as e:
                raise WebSocketError(f"Failed to send system_ready: {e}") from e

        except Exception as e:
            logger.error(f"❌ Initialization error: {e}")
            user_msg = (str(e) if isinstance(e, ConfigurationError)
                        else "Failed to initialize providers")
            try:
                await websocket.send_json({"type": "provider_error", "retryable": False,
                                           "message": user_msg})
                await websocket.close(code=1011)
            except Exception:
                pass
            raise ProviderInitializationError(f"Failed to initialize providers: {e}") from e

        # Helper functions for sending messages to the frontend and handling transcripts/errors
        async def send_transcription(text: str):
            try:
                # Send the user transcription to the frontend for display
                await websocket.send_json({
                    "type": "transcript",
                    "speaker": "user",
                    "text": text
                })
            except Exception as e:
                logger.error(f"WebSocket error sending transcription: {e}")
                
        # Helper function to send error messages to the frontend
        async def send_error_message(message: str):
            try:
                await websocket.send_json({"type": "error", "message": message})
            except Exception as e:
                logger.error(f"WebSocket error sending error message: {e}")
        
        async def _stop_stt_and_wait():
            """Stop STT and wait for shutdown when the provider supports it."""
            stop_and_wait = getattr(
                session.stt_provider,
                "stop_streaming_and_wait",
                None,
            )

            if callable(stop_and_wait):
                await stop_and_wait()
            else:
                session.stt_provider.stop_streaming()
                
        # Track background tasks so they can be cancelled during Stop.
        transcript_tasks: set[asyncio.Task] = set()
        reconnect_tasks: set[asyncio.Task] = set() 
        stt_failure = None            # STTPermanentError waiting to end the session
        stt_failures = 0              # stream failures since the last transcript
        stt_starting = False          # True until the Start request has STT ready
        greeting_task = None
        transcript_processing_lock = asyncio.Lock() 
        held_prefix = ""              # a final that looks cut off, waiting for its continuation
        held_flush_task = None
        last_speech_start_time = 0.0
              
        async def _process_final_transcript(
            text: str,
            speech_end_time: float,
            stt_final_time: float,
        ) -> None:
            """Process final transcripts sequentially."""
            nonlocal held_prefix
            async with transcript_processing_lock:
                if session_stopping or not conversation_started:
                    logger.info(
                        "%s [STT] Dropping transcript that arrived after the session ended: %r",
                        log_prefix, text,
                    )
                    return
                if held_prefix:
                    text = f"{held_prefix} {text}".strip()
                    held_prefix = ""

                # A final that is only "Stop." / "Wait." / "Pause." means the user
                # wants silence, not an answer, and must never end the session.
                # Show it in the chat, skip the LLM, and forget any cancelled turn
                # so the next sentence is not merged with it.
                if is_interrupt_only(text):
                    logger.info(
                        "%s [BARGE-IN] Final %r is only an interrupt word; not sending to LLM",
                        log_prefix, text,
                    )
                    session.merge_candidate_text = None
                    session.merge_candidate_time = 0.0
                    try:
                        await send_transcription(text)
                    except Exception:
                        logger.exception("%s Failed to send user transcription", log_prefix)
                    return

                # No sentence-ending punctuation usually means the turn was cut off
                # mid-sentence. If the user starts speaking again, hold and merge.
                if _looks_cut_off(text):
                    reference = speech_end_time or (stt_final_time - 1.0)
                    if last_speech_start_time <= reference:
                        await asyncio.sleep(getattr(settings, "cut_off_hold_ms", 500) / 1000)
                    if last_speech_start_time > reference:
                        held_prefix = text
                        logger.info(
                            "%s [STT] Final looks cut off and speech resumed; "
                            "holding to merge with the next final: %r",
                            log_prefix, text,
                        )
                        _schedule_held_flush()
                        return

                try:
                    await send_transcription(text)
                except Exception:
                    logger.exception(
                        "%s Failed to send user transcription",
                        log_prefix,
                    )

                await _handle_message(
                    text,
                    speech_end_time,
                    stt_final_time,
                )

        def _schedule_held_flush() -> None:
            nonlocal held_flush_task
            if held_flush_task is not None and not held_flush_task.done():
                held_flush_task.cancel()
            held_flush_task = asyncio.create_task(_flush_held())
            transcript_tasks.add(held_flush_task)
            held_flush_task.add_done_callback(transcript_tasks.discard)

        async def _flush_held() -> None:
            """If no continuation final arrives after the user goes quiet, process the held text."""
            nonlocal held_prefix
            while held_prefix:
                await asyncio.sleep(0.25)
                if time.time() - session.last_activity_time < 1.0:
                    continue
                async with transcript_processing_lock:
                    text, held_prefix = held_prefix, ""
                    if not text:
                        return
                    logger.info("%s [STT] No continuation arrived; processing held text: %r",
                                log_prefix, text)
                    try:
                        await send_transcription(text)
                    except Exception:
                        logger.exception("%s Failed to send user transcription", log_prefix)
                    await _handle_message(text, 0.0, time.perf_counter())
                return

        # Events from local VAD and AssemblyAI can arrive in either order.
        # Pair them in FIFO order before processing a final transcript.
        pending_speech_end_times = deque()
        pending_final_transcripts = deque()       
        MAX_PAIR_AGE_SECONDS = 5.0  # a VAD end older than this can't belong to this final

        def _dispatch_paired_transcripts() -> None:
            while pending_final_transcripts:
                text, stt_final_time = pending_final_transcripts[0]

                # Drop orphaned VAD end times (no transcript ever arrived for them).
                while (pending_speech_end_times
                    and stt_final_time - pending_speech_end_times[0] > MAX_PAIR_AGE_SECONDS):
                    stale = pending_speech_end_times.popleft()
                    logger.warning("%s [STT] Dropped orphan speech-end (%.1fs old)",
                                log_prefix, stt_final_time - stale)

                # Newest VAD end that happened BEFORE this final transcript.
                candidates = [t for t in pending_speech_end_times if t <= stt_final_time]
                if candidates:
                    speech_end_time = candidates[-1]
                    while pending_speech_end_times and pending_speech_end_times[0] <= speech_end_time:
                        pending_speech_end_times.popleft()   # consume it and anything older
                elif pending_speech_end_times:
                    # Final arrived BEFORE local VAD ended (AssemblyAI endpointed first).
                    pending_speech_end_times.popleft()
                    speech_end_time = 0.0                     # STT latency not meaningful
                else:
                    # AssemblyAI endpointed before the local VAD ended. Don't wait
                    # for the VAD; process now. STT latency isn't measurable here.
                    speech_end_time = 0.0

                pending_final_transcripts.popleft()
                if speech_end_time:
                    logger.info("%s [STT] Paired: latency=%.2f ms", log_prefix,
                                (stt_final_time - speech_end_time) * 1000)

                task = asyncio.create_task(
                    _process_final_transcript(text, speech_end_time, stt_final_time))
                transcript_tasks.add(task)
                task.add_done_callback(transcript_tasks.discard)


        # Callback for receiving transcripts from the STT provider.
        def on_transcript(text: str, is_final: bool) -> None:
            """Queue final transcripts until their VAD timestamps are available."""
            if session_stopping or not conversation_started:
                return

            nonlocal stt_failures
            if text:
                stt_failures = 0
                session.last_idle_reset_time = time.time()     # the user said something
            
            if text and not is_final:
                if session.is_speaking and session.state == "speaking":
                    _on_partial_while_speaking(text)
                return

            if not text or not is_final:
                return

            # A turn that STT ends during the reply is judged like a partial. A
            # queued final waits behind the reply, so it cannot interrupt by
            # itself and would only be answered after the reply finished.
            if session.is_speaking and session.state == "speaking":
                _on_partial_while_speaking(text)
                if session.tts_generation != last_cancelled_generation:
                    logger.info("%s [BARGE-IN] Not interrupting; ignoring final %r",
                                log_prefix, text)
                    return

            if session.is_speaking or (
                time.monotonic() - session.last_reply_end_time < ECHO_TAIL_S
            ):
                cleaned = strip_echo_prefix(text, session.echo_ref)
                if not cleaned:
                    logger.info("%s [STT] Dropping echo of the assistant's own voice: %r",
                                log_prefix, text)
                    return
                text = cleaned
            stt_final_time = time.perf_counter()
            
            logger.info(
                "%s [STT TIMING] Final transcript callback | "
                "monotonic=%.6f",
                log_prefix,
                stt_final_time,
            )

            pending_final_transcripts.append(
                (text, stt_final_time)
            )

            logger.info(
                "%s [STT] Final transcript received: %s",
                log_prefix,
                text,
            )

            logger.debug(
                "%s [STT] Pending final transcripts=%d | "
                "Pending speech-end timestamps=%d",
                log_prefix,
                len(pending_final_transcripts),
                len(pending_speech_end_times),
            )

            _dispatch_paired_transcripts()
        
        # Callback for handling errors from the STT provider
        stt_reconnecting = False

        async def _reconnect_stt() -> None:
            """Re-open the STT stream after the provider connection drops."""
            if session_stopping or not conversation_started:
                return
            nonlocal stt_reconnecting
            if stt_reconnecting:
                return
            stt_reconnecting = True
            try:
                for attempt in range(1, 4):
                    if session_stopping or not conversation_started or stt_failure:
                        return
                    # Let the old stream task finish its cleanup first.
                    old_task = getattr(session.stt_provider, "_stream_task", None)
                    if old_task is not None and not old_task.done():
                        try:
                            await asyncio.wait_for(asyncio.shield(old_task), 5)
                        except Exception:
                            pass

                    logger.warning(
                        "%s [STT] Reconnecting (attempt %d/3)",
                        log_prefix,
                        attempt,
                    )
                    session.stt_provider.start_streaming(
                        on_transcript=on_transcript,
                        on_error=on_error,
                    )

                    for _ in range(300):
                        if session.stt_provider.is_ready:
                            break
                        await asyncio.sleep(0.05)

                    if session.stt_provider.is_ready:
                        logger.info("%s [STT] Reconnected", log_prefix)
                        return

                    await asyncio.sleep(attempt)

                logger.error("%s [STT] Reconnect failed", log_prefix)
                if conversation_started and not session_stopping:
                    _fail_stt(STTPermanentError("reconnect_failed"))
            finally:
                stt_reconnecting = False

        def on_error(e: Exception):
            nonlocal stt_failures
            if session_stopping or stt_failure:
                return

            if isinstance(e, STTPermanentError):
                _fail_stt(e)
                return

            asyncio.create_task(send_error_message(str(e)))

            # While starting, the Start path reports a stream that never gets ready.
            if not conversation_started or stt_starting:
                return

            stt_failures += 1
            if stt_failures >= MAX_CONSECUTIVE_FAILURES:
                _fail_stt(STTPermanentError("repeated_failures", str(e)[:200]))
                return
            task = asyncio.create_task(_reconnect_stt())
            reconnect_tasks.add(task)
            task.add_done_callback(reconnect_tasks.discard)

        def _fail_stt(exc: STTPermanentError) -> None:
            """Stop listening and end the session with a spoken apology."""
            nonlocal stt_failure, stt_accepting
            if stt_failure or not conversation_started:
                return
            stt_failure = exc
            stt_accepting = False
            if greeting_task is not None:      # no point finishing the greeting
                greeting_task.cancel()
            if not stt_starting:      # otherwise the Start path ends it
                task = asyncio.create_task(_end_session_for_stt_failure())
                reconnect_tasks.add(task)          # Stop cancels it
                task.add_done_callback(reconnect_tasks.discard)

        async def _end_session_for_stt_failure() -> None:
            nonlocal stt_failure, stt_accepting, conversation_started
            exc = stt_failure
            conversation_started = False     # no new turns or reconnects from here on
            stt_accepting = False
            try:
                early_audio_buffer.clear()
                await agent._cancel_tts(websocket, send_stop_audio=True, reason="stt_failed")
                async with transcript_processing_lock:     # let the cancelled turn finish
                    await agent.report_permanent_failure(websocket, exc)
                    agent.reset_session_ended()
                    try:
                        await _stop_stt_and_wait()
                    except Exception:
                        logger.exception("%s Failed to stop STT after its failure", log_prefix)
                    vad_manager.reset()
                    vad_buffer.clear()
                    stt_send_buffer.clear()
                    pending_speech_end_times.clear()
                    pending_final_transcripts.clear()
                    session.reset_session()
                    await websocket.send_json({"type": "session_ended"})
            except Exception:
                logger.exception("%s Failed to end the session after an STT failure", log_prefix)
            finally:
                stt_failure = None

        # Helper function to handle user messages, send them to the agent, and manage session state
        async def _handle_message(
            text: str,
            speech_end_time: float,
            stt_final_time: float,
        ):
            nonlocal stt_accepting, conversation_started
            logger.info(
                "%s User message received: %s",
                log_prefix,
                text,
            )
            if speech_end_time > 0:
                session.start_turn_latency(
                    speech_end_time,
                    stt_final_time,
                )
            else:
                # Keep the turn metrics valid without reporting a false STT latency.
                logger.warning(
                    "%s [STT] Cannot calculate STT latency: "
                    "speech-end timestamp is unavailable",
                    log_prefix,
                )

                session.start_turn_latency(
                    stt_final_time,
                    stt_final_time,
                )

            stt_latency = (
                stt_final_time - speech_end_time
            ) * 1000 if speech_end_time > 0 else 0.0
                
            logger.info(
                "%s [STT] Final transcript received: %s | latency=%.2f ms",
                session.log_prefix(),
                text,
                stt_latency,
            )

            try:
                await agent.handle_user_message(text, websocket)
            finally:
                metrics = session.finish_turn_latency()
                logger.info(
                    "%s LATENCY | STT=%.2fms | LLM=%.2fms | TTS=%.2fms | TOTAL=%.2fms",
                    log_prefix,
                    metrics.get("stt_latency", 0),
                    metrics.get("llm_latency", 0),
                    metrics.get("tts_latency", 0),
                    metrics.get("total_turn_latency", 0),
                )

            if agent.session_ended:
                logger.info(
                    "%s Session end detected - cleaning up",
                    log_prefix,
                )
                stt_accepting = False
                conversation_started = False
                agent.reset_session_ended()
                try:
                    await _stop_stt_and_wait()
                except Exception as e:
                    logger.exception(
                        "%s Failed to stop STT during Stop: %s",
                        log_prefix,
                        e,
                    )
                    raise
                session.reset_session()

                try:
                    await websocket.send_json({"type": "session_ended"})
                except Exception as e:
                    raise WebSocketError(f"Failed to send session_ended: {e}") from e

        # Process incoming PCM audio through VAD, stream detected speech
        # frames to STT in batches, handle speech state transitions and
        # barge-in, and finalize the STT turn when the utterance ends.
        barge_in_speech_frames = 0
        endpoint_owed = False   # a ForceEndpoint was cancelled and must still be issued
        # Speech frames seen since the last ForceEndpoint. Short bursts
        # (coughs, clicks, speaker echo) should not finalize the STT turn,
        # otherwise real sentences get chopped into fragments like "Oh."
        endpoint_speech_frames = 0
        # When the user's last speech ended during a reply, without a ForceEndpoint.
        reply_speech_end_time = 0.0
        MIN_ENDPOINT_SPEECH_FRAMES = 10  # 200 ms at 20 ms frames
        # Silence sent after speech that ends during a reply: 800 ms of PCM16 at
        # 16 kHz. STT returns the last words only once more audio follows them.
        BARGE_IN_TAIL_SILENCE = b"\x00" * 25600
        endpoint_rms_stats = {
            "count": 0,
            "sum": 0.0,
            "min": None,
            "max": None,
        }

        barge_in_rms_response_key = None
        barge_in_rms_stats = {
            "speech": {"count": 0, "sum": 0.0, "min": None, "max": None},
            "non_speech": {"count": 0, "sum": 0.0, "min": None, "max": None},
        }
        
        # RMS calculation for little-endian signed PCM16 audio
        try:
            def _pcm16_frame_rms(frame: bytes) -> float:
                n = len(frame) // 2
                if n == 0:
                    return 0.0
                a = np.frombuffer(frame, dtype="<i2", count=n).astype(np.float64)
                return float(np.sqrt(np.mean(a * a)))
        except ImportError:
            def _pcm16_frame_rms(frame: bytes) -> float:
                sample_count = len(frame) // 2
                if sample_count == 0:
                    return 0.0
                total = sum(s * s for (s,) in struct.iter_unpack("<h", frame[:sample_count * 2]))
                return math.sqrt(total / sample_count)

        def _log_and_reset_barge_in_rms(reason: str) -> None:
            """Log one response-period snapshot, then clear it atomically."""
            speech = barge_in_rms_stats["speech"]
            non_speech = barge_in_rms_stats["non_speech"]
            response_key = barge_in_rms_response_key
            if response_key is None:
                return

            def _formatted_stats(stats):
                if not stats["count"]:
                    return "n/a", "n/a", "n/a"
                return (
                    f"{stats['min']:.2f}",
                    f"{stats['max']:.2f}",
                    f"{stats['sum'] / stats['count']:.2f}",
                )

            speech_min, speech_max, speech_avg = _formatted_stats(speech)
            non_speech_min, non_speech_max, non_speech_avg = _formatted_stats(non_speech)
            try:
                logger.info(
                    "%s [BARGE-IN RMS SHADOW] event=%s response_id=%s "
                    "tts_generation=%s vad_positive_frames=%d "
                    "vad_positive_rms_min_pcm16_lsb=%s "
                    "vad_positive_rms_max_pcm16_lsb=%s "
                    "vad_positive_rms_avg_pcm16_lsb=%s vad_negative_frames=%d "
                    "vad_negative_rms_min_pcm16_lsb=%s "
                    "vad_negative_rms_max_pcm16_lsb=%s "
                    "vad_negative_rms_avg_pcm16_lsb=%s",
                    log_prefix,
                    reason,
                    response_key[0],
                    response_key[1],
                    speech["count"],
                    speech_min,
                    speech_max,
                    speech_avg,
                    non_speech["count"],
                    non_speech_min,
                    non_speech_max,
                    non_speech_avg,
                )
            finally:
                _reset_barge_in_rms_stats()

        def _reset_barge_in_rms_stats() -> None:
            nonlocal barge_in_rms_response_key
            barge_in_rms_response_key = None
            for stats in barge_in_rms_stats.values():
                stats["count"] = 0
                stats["sum"] = 0.0
                stats["min"] = None
                stats["max"] = None

        def _add_barge_in_rms(is_speech: bool, frame_rms: float) -> None:
            stats = barge_in_rms_stats["speech" if is_speech else "non_speech"]
            stats["count"] += 1
            stats["sum"] += frame_rms
            stats["min"] = frame_rms if stats["min"] is None else min(stats["min"], frame_rms)
            stats["max"] = frame_rms if stats["max"] is None else max(stats["max"], frame_rms)

        # Strong references so background endpoint tasks aren't garbage-collected.
        endpoint_tasks: set[asyncio.Task] = set()
        # Only tasks still inside this grace period can be cancelled when
        # VAD confirms that the user has resumed speaking.
        pending_endpoint_tasks: dict[float, asyncio.Task] = {}
        ENDPOINT_GRACE_PERIOD_SECONDS = 0.05

        async def _force_end_turn(speech_end_time: float) -> None:
            hold = ENDPOINT_GRACE_PERIOD_SECONDS
            try:
                # If the last words sound unfinished, wait longer before ending the
                # turn. A new speech_started event cancels this task.
                partial = getattr(session.stt_provider, "last_partial", "")
                if _looks_unfinished(partial):
                    hold = getattr(settings, "incomplete_turn_hold_ms", 900) / 1000
                    logger.info(
                        "%s [STT] Last words sound unfinished; holding ForceEndpoint %.0f ms: %r",
                        log_prefix, hold * 1000, partial[-60:],
                    )
                await asyncio.sleep(hold)
            except asyncio.CancelledError:
                try:
                    pending_speech_end_times.remove(speech_end_time)
                except ValueError:
                    pass
                pending_endpoint_tasks.pop(speech_end_time, None)
                logger.info(
                    "%s [STT] Pending ForceEndpoint cancelled before provider call "
                    "during %.0f ms grace period",
                    log_prefix,
                    hold * 1000,
                )
                raise

            # From this point onward the provider call is about to begin;
            # cancelling the local task cannot undo a ForceEndpoint already sent.
            pending_endpoint_tasks.pop(speech_end_time, None)
            force_endpoint_start = time.perf_counter()
            
            logger.info(
                "%s [STT TIMING] ForceEndpoint initiated | "
                "speech_end_to_forceendpoint_start=%.2f ms | monotonic=%.6f",
                log_prefix,
                (force_endpoint_start - speech_end_time) * 1000,
                force_endpoint_start,
            )

            logger.debug(
                "%s [STT] Endpoint timestamp queued. Pending=%d",
                log_prefix,
                len(pending_speech_end_times),
            )

            try:
                sent = await session.stt_provider.force_end_turn(
                    fallback_callback=on_transcript
                )
                
                force_endpoint_completed = time.perf_counter()

                if sent is False:
                    # The provider did not send ForceEndpoint.
                    try:
                        pending_speech_end_times.remove(speech_end_time)
                    except ValueError:
                        pass

                    logger.warning(
                        "%s [STT] ForceEndpoint was not sent; "
                        "discarded its timestamp",
                        log_prefix,
                    )
                    return

                logger.info(
                    "%s [STT TIMING] ForceEndpoint completed | "
                    "call_duration=%.2f ms | monotonic=%.6f",
                    log_prefix,
                    (force_endpoint_completed - force_endpoint_start) * 1000,
                    force_endpoint_completed,
                )

                # A transcript might have arrived before the timestamp
                # was available for pairing.
                _dispatch_paired_transcripts()

            except Exception:
                try:
                    pending_speech_end_times.remove(speech_end_time)
                except ValueError:
                    pass

                logger.exception(
                    "%s [STT] ForceEndpoint failed",
                    log_prefix,
                )

        
        # Helper function to check if STT can receive audio (ready and not muted)
        def _stt_can_receive_audio() -> bool:
            return (
                session.stt_provider.is_ready
                and not session.stt_provider.is_muted
            )

        # Wait for STT to become unmuted and ready after a barge-in event, with a timeout.
        async def _wait_for_stt_ready_after_barge_in(
            timeout: float = 3.0,
        ) -> bool:
            deadline = asyncio.get_running_loop().time() + timeout

            while asyncio.get_running_loop().time() < deadline:
                if _stt_can_receive_audio():
                    return True

                await asyncio.sleep(0.01)

            logger.warning(
                "%s [STT] Timed out waiting for STT to become unmuted and ready",
                log_prefix,
            )
            return False
        
        def _spawn(coro):
            task = asyncio.create_task(coro)
            transcript_tasks.add(task)
            task.add_done_callback(transcript_tasks.discard)
            return task

        async def _send_volume(kind: str) -> None:
            try:
                await websocket.send_json({"type": kind})
            except Exception:
                pass

        async def _duck_then_restore(words: set, generation: int) -> None:
            nonlocal ducked
            await _send_volume("duck")
            await asyncio.sleep(DUCK_DECISION_S)
            if ducked:
                ducked = False
                restored_words.update((generation, w) for w in words)
                logger.info("%s [BARGE-IN] No second word; restoring volume", log_prefix)
                await _send_volume("unduck")

        async def _cancel_for_barge_in() -> None:
            nonlocal ducked
            ducked = False
            await agent._cancel_tts(websocket, send_stop_audio=True, reason="barge-in-partial")
            await _send_volume("unduck")
            if session.state == "speaking":
                session.set_state("listening")
            _end_interrupting_turn()

        def _end_interrupting_turn() -> None:
            """End the STT turn of speech that stopped the reply after it had ended.

            Speech that ends during a reply gets no ForceEndpoint, so without this
            the assistant stays silent until the user speaks again. If the user is
            still talking, the normal speech_ended path handles it.
            """
            nonlocal reply_speech_end_time
            speech_end_time, reply_speech_end_time = reply_speech_end_time, 0.0
            if not speech_end_time or session.user_is_speaking:
                return
            if not getattr(session.stt_provider, "last_partial", ""):
                return                   # STT has already delivered the final
            logger.info("%s [BARGE-IN] Speech had already ended; ending the STT turn now",
                        log_prefix)
            pending_speech_end_times.append(speech_end_time)
            task = asyncio.create_task(_force_end_turn(speech_end_time))
            endpoint_tasks.add(task)
            pending_endpoint_tasks[speech_end_time] = task
            task.add_done_callback(endpoint_tasks.discard)

        def _on_partial_while_speaking(text: str) -> None:
            nonlocal ducked, duck_restore_task, last_cancelled_generation
            generation = session.tts_generation
            if generation == last_cancelled_generation:
                return
            # Before any reply audio has been sent nothing can be echo, so any
            # real word means the user is still finishing their sentence: cancel
            # at once (no audio played, so the next final is merged).
            before_audio = not session.reply_audio_sent
            if before_audio and is_restatement(text, agent._inflight_user_text):
                logger.info("%s [BARGE-IN] Ignoring STT re-transcription of the "
                            "current question: %r", log_prefix, text)
                return
            if before_audio:
                words = [w for w in words_of(text) if w not in FILLERS]
            else:
                words = user_words(text, session.echo_ref)
            if not words:
                return                           # echo or filler: ignore
            if before_audio or len(words) >= 2 or any(w in INTERRUPT_WORDS for w in words):
                last_cancelled_generation = generation
                if duck_restore_task is not None:
                    duck_restore_task.cancel()
                logger.info("%s [BARGE-IN] Words over the reply %r; cancelling", log_prefix, words)
                _spawn(_cancel_for_barge_in())
                return
            if ducked or (generation, words[0]) in restored_words:
                return
            ducked = True
            logger.info("%s [BARGE-IN] One non-echo word %r; ducking", log_prefix, words)
            duck_restore_task = _spawn(_duck_then_restore(set(words), generation))

        async def send_audio_to_stt(pcm_bytes: bytes):
            nonlocal barge_in_speech_frames
            nonlocal endpoint_speech_frames
            nonlocal barge_in_confirmed
            nonlocal last_speech_start_time
            nonlocal endpoint_owed
            nonlocal reply_speech_end_time
            nonlocal barge_in_rms_response_key
            nonlocal endpoint_rms_stats

            try:
                
                # Process through VAD
                vad_buffer.extend(pcm_bytes)
                
                while len(vad_buffer) >= FRAME_SIZE:
                    frame = bytes(vad_buffer[:FRAME_SIZE])
                    del vad_buffer[:FRAME_SIZE]

                    is_speech = vad.is_speech(frame)
                    
                    frame_rms = _pcm16_frame_rms(frame)

                    events = vad_manager.process_frame(is_speech)

                    # Shadow telemetry is scoped to one TTS response generation.
                    # It observes every incoming frame while speaking, without
                    # affecting VAD, the candidate counter, or audio forwarding.
                    assistant_speaking = (
                        session.state == "speaking" and session.is_speaking
                    )

                    # Diagnostic only: measure VAD-positive frames outside TTS.
                    if is_speech and not assistant_speaking:
                        endpoint_rms_stats["count"] += 1
                        endpoint_rms_stats["sum"] += frame_rms

                        current_min = endpoint_rms_stats["min"]
                        current_max = endpoint_rms_stats["max"]

                        endpoint_rms_stats["min"] = (
                            frame_rms if current_min is None
                            else min(current_min, frame_rms)
                        )
                        endpoint_rms_stats["max"] = (
                            frame_rms if current_max is None
                            else max(current_max, frame_rms)
                        )
                    if assistant_speaking:
                        response_key = (
                            session.current_response_id,
                            session.tts_generation,
                        )
                        if (
                            barge_in_rms_response_key is not None
                            and response_key != barge_in_rms_response_key
                        ):
                            _log_and_reset_barge_in_rms(
                                "response_generation_changed"
                            )
                        barge_in_rms_response_key = response_key
                        _add_barge_in_rms(
                            is_speech,
                            frame_rms,
                        )
                    elif barge_in_rms_response_key is not None:
                        _log_and_reset_barge_in_rms("assistant_stopped")

                    # Buffer audio for STT: the whole confirmed utterance (not only
                    # the frames the VAD flags as speech) plus a short pre-roll.
                    if is_speech:
                        endpoint_speech_frames += 1
                        
                        if endpoint_speech_frames >= MIN_ENDPOINT_SPEECH_FRAMES:
                            session.last_activity_time = time.time()

                    utterance_audio = audio_gate.push(
                        frame, is_speech, vad_manager.in_speech,
                        "speech_started" in events, "speech_ended" in events,
                    )
                    if "speech_ended" in events:
                        logger.info(
                            "%s [STT] Utterance audio: %d frames sent, %d flagged as speech",
                            log_prefix, audio_gate.frames_sent, audio_gate.speech_frames,
                        )
                    if utterance_audio:
                        stt_send_buffer.extend(utterance_audio)

                        if (len(stt_send_buffer) >= 3200
                            and _stt_can_receive_audio()):
                            logger.debug(
                                "%s Sending %d bytes to STT",
                                log_prefix,
                                len(stt_send_buffer),
                            )

                            await session.stt_provider.send_audio(
                                bytes(stt_send_buffer)
                            )

                            stt_send_buffer.clear()
                    # Speech-start event: log the transition.
                    if "speech_started" in events:
                        last_speech_start_time = time.perf_counter()
                        session.user_is_speaking = True
                        session.user_speech_segment += 1
                        reply_speech_end_time = 0.0
                        # A new utterance began during the endpoint grace period.
                        # Cancel only endpoint tasks that have not called the
                        # STT provider yet; an already-sent ForceEndpoint cannot
                        # be undone locally.
                        for endpoint_time, endpoint_task in list(
                            pending_endpoint_tasks.items()
                        ):
                            if not endpoint_task.done():
                                logger.info(
                                    "%s [STT] Speech resumed; cancelling pending "
                                    "ForceEndpoint before provider call",
                                    log_prefix,
                                )
                                endpoint_task.cancel()
                                endpoint_owed = True
                                pending_endpoint_tasks.pop(endpoint_time, None)
                                try:
                                    pending_speech_end_times.remove(endpoint_time)
                                except ValueError:
                                    pass

                        # Drop the previous end time so latency metrics are not
                        # measured from a stale endpoint.
                        session.speech_end_time = 0.0
                        logger.info(
                            "%s [VAD] Speech started state=%s",
                            log_prefix,
                            session.state,
                        )
             
                    # Maximum segment duration: flush audio, but do NOT end the STT turn.
                    if "max_utterance" in events:
                        logger.info(
                            "%s [VAD] Maximum segment reached; flushing audio without "
                            "ending the STT turn",
                            log_prefix,
                        )

                        if stt_send_buffer and _stt_can_receive_audio():
                            if len(stt_send_buffer) < 1600:
                                stt_send_buffer.extend(
                                    b"\x00" * (1600 - len(stt_send_buffer))
                                )

                            await session.stt_provider.send_audio(bytes(stt_send_buffer))
                            stt_send_buffer.clear()
                    
                    # Genuine speech end: flush audio and finalize the STT turn.
                    if "speech_ended" in events:
                        session.user_is_speaking = False
                        # While the assistant speaks, barge-in is decided from partials,
                        # so the turn is not force-ended. Flush the last words to STT.
                        if session.state == "speaking" and not barge_in_confirmed:
                            if (endpoint_speech_frames >= MIN_ENDPOINT_SPEECH_FRAMES
                                    and _stt_can_receive_audio()):
                                logger.debug(
                                    "%s [STT] Speech ended during reply; flushing "
                                    "%d bytes + tail silence",
                                    log_prefix,
                                    len(stt_send_buffer),
                                )
                                await session.stt_provider.send_audio(
                                    bytes(stt_send_buffer) + BARGE_IN_TAIL_SILENCE
                                )
                                reply_speech_end_time = time.perf_counter()

                            stt_send_buffer.clear()
                            endpoint_speech_frames = 0
                            continue

                        
                        speech_end_time = time.perf_counter()
                        session.speech_end_time = speech_end_time

                        logger.info(
                            "%s [STT TIMING] VAD speech ended | monotonic=%.6f",
                            log_prefix,
                            speech_end_time,
                        )
                        if endpoint_rms_stats["count"]:
                            logger.info(
                                "%s [VAD RMS SHADOW] state=%s frames=%d "
                                "rms_min=%.2f rms_max=%.2f rms_avg=%.2f",
                                log_prefix,
                                session.state,
                                endpoint_rms_stats["count"],
                                endpoint_rms_stats["min"],
                                endpoint_rms_stats["max"],
                                endpoint_rms_stats["sum"] / endpoint_rms_stats["count"],
                            )

                        endpoint_rms_stats = {
                            "count": 0,
                            "sum": 0.0,
                            "min": None,
                            "max": None,
                        }
                        speech_frames_in_turn = endpoint_speech_frames
                        endpoint_speech_frames = 0

                        # Reset only after the utterance has ended.
                        barge_in_confirmed = False

                        if (speech_frames_in_turn < MIN_ENDPOINT_SPEECH_FRAMES
                            and not endpoint_owed) :
                            logger.debug(
                                "%s [VAD] Speech too short for ForceEndpoint: %d frames",
                                log_prefix,
                                speech_frames_in_turn,
                            )
                            stt_send_buffer.clear()
                            continue

                        # Queue the timestamp BEFORE any further await.
                        # AssemblyAI may already have delivered its final
                        # transcript while local VAD was detecting silence.
                        pending_speech_end_times.append(speech_end_time)

                        # Make sure STT is ready before sending buffered audio.
                        if not _stt_can_receive_audio():
                            logger.info(
                                "%s [STT] Waiting for provider to become ready "
                                "before flushing buffered speech",
                                log_prefix,
                            )

                            if not await _wait_for_stt_ready_after_barge_in():
                                try:
                                    pending_speech_end_times.remove(speech_end_time)
                                except ValueError:
                                    pass
                                logger.warning(
                                    "%s [STT] Provider not ready; discarding "
                                    "buffered speech and endpoint timestamp",
                                    log_prefix,
                                )
                                continue

                        # Flush the remaining speech audio.
                        if stt_send_buffer:
                            if len(stt_send_buffer) < 1600:
                                stt_send_buffer.extend(
                                    b"\x00" * (1600 - len(stt_send_buffer))
                                )

                            logger.info(
                                "%s [STT] Sending final buffered audio: %d bytes",
                                log_prefix,
                                len(stt_send_buffer),
                            )

                            await session.stt_provider.send_audio(
                                bytes(stt_send_buffer)
                            )

                            stt_send_buffer.clear()

                        logger.info(
                            "%s Sending ForceEndpoint to STT",
                            log_prefix,
                        )

                        task = asyncio.create_task(
                            _force_end_turn(speech_end_time)
                        )
                        endpoint_owed = False
                        endpoint_tasks.add(task)
                        pending_endpoint_tasks[speech_end_time] = task
                        task.add_done_callback(endpoint_tasks.discard)
                    
            except Exception as e:
                logger.exception(
                    "%s Audio processing failed ",
                    log_prefix
                )
                if (
                    isinstance(e, STTConnectionError)
                    and conversation_started
                    and not session_stopping
                ):
                    task = asyncio.create_task(_reconnect_stt())
                    reconnect_tasks.add(task)
                    task.add_done_callback(reconnect_tasks.discard)
        
        
        # Idle watchdog: if the user stops speaking for a while, prompt them to continue or end session.
        async def _idle_watchdog():
            nonlocal stt_accepting, conversation_started
            idle_limit = settings.idle_timeout_seconds
            if idle_limit <= 0:
                return
            prompts = settings.idle_prompts
            count = 0
            while True:
                await asyncio.sleep(0.5)
                if not (conversation_started and stt_accepting) or session_stopping:
                    count = 0
                    continue
                if session.state == "processing":
                    count = 0                      # the user spoke; start over
                    continue
                if session.state != "listening":
                    continue
                if time.time() - session.last_idle_reset_time < idle_limit:
                    continue
                try:
                    if count < len(prompts):
                        text = prompts[count]
                        count += 1
                        logger.info("%s [IDLE] Prompting user (%d/%d)", log_prefix, count, len(prompts))
                        await agent.speak_idle_prompt(websocket, text)
                        if agent.session_ended:          # TTS failed permanently
                            stt_accepting = False
                            conversation_started = False
                            agent.reset_session_ended()
                            await _stop_stt_and_wait()
                            session.reset_session()
                            await websocket.send_json({"type": "session_ended"})
                            count = 0
                    else:
                        logger.info("%s [IDLE] No response; ending session", log_prefix)
                        await agent._handle_terminal_response(
                            websocket=websocket,
                            intent="end_conversation",
                            response=settings.idle_goodbye,
                        )
                        stt_accepting = False
                        conversation_started = False
                        agent.reset_session_ended()
                        await _stop_stt_and_wait()
                        session.reset_session()
                        count = 0
                except Exception:
                    logger.exception("%s [IDLE] Idle handling failed", log_prefix)

        idle_task = asyncio.create_task(_idle_watchdog())

        # Main loop 
        try:
            while True:
                message = await websocket.receive()
                # if "bytes" in message:
                #     logger.info(f"Received audio from browser: {len(message['bytes'])} bytes")

                if message["type"] == "websocket.disconnect":
                    break

                if "bytes" in message:
                    pcm_bytes = message["bytes"]  # This is pcm from browser
                    #Only after greeting and stt start will stt_accepting be set to true
                    if stt_accepting:
                        await send_audio_to_stt(pcm_bytes)
                    #User clicks start ,greeting plays and starts speaking.STT still connecting 
                    elif conversation_started:
                        early_audio_buffer.append(pcm_bytes)
                    # User hasnt pressed start
                    continue
                
                # Text data sent from frontend
                if "text" in message:
                    try:
                        data = json.loads(message["text"])
                    except Exception:
                        continue
                else:
                    continue
                # User clicks start.Prevents the user from starting the session twice.
                if (data.get("type") == "start" and not conversation_started
                        and not stt_failure):      # not while a failed session is closing
                    if not validation_task.done():
                        await websocket.send_json({"type": "validating_providers"})
                    try:
                        await validation_task
                    except Exception as e:
                        logger.error("%s Provider validation failed: %s", log_prefix, e)
                        await websocket.send_json({
                            "type": "provider_error",
                            "retryable": True,
                            "message": getattr(e, "user_message", "Provider check failed"),
                        })
                        validation_task = _start_validation()   # next Start retries
                        continue                    

                    # A finished warm-up may already know the call cannot work.
                    # Never wait for it: the same failure is handled later too.
                    warm_failure = (
                        warmup_task.result() if warmup_task.done() else None
                    )
                    if warm_failure:
                        await agent.report_permanent_failure(websocket, warm_failure)
                        agent.reset_session_ended()
                        session.reset_session()
                        await websocket.send_json({"type": "session_ended"})
                        warmup_task = asyncio.create_task(_warm_providers())  # recheck
                        continue

                    conversation_started = True
                    stt_starting = True
                    stt_failures = 0
                    # Re-warm the LLM connection while the greeting plays
                    _warm = getattr(llm_provider, "warmup", None)
                    if callable(_warm):
                        rewarm = asyncio.get_running_loop().run_in_executor(None, _warm)
                        # A permanent failure is reported by the turn itself.
                        rewarm.add_done_callback(lambda f: f.cancelled() or f.exception())
                    try:
                        # Send a greeting_started message to the frontend to indicate that the greeting is about to be played
                        await websocket.send_json({"type": "greeting_started"})
                        # Open websocket and connect to STT provider for streaming
                        session.stt_provider.start_streaming(
                            on_transcript=on_transcript,
                            on_error=on_error,
                        )
                        
                        logger.info(
                            "%s STT connection task scheduled",
                            log_prefix,
                        )
                    except Exception as e:
                        raise WebSocketError(f"Failed to send greeting_started: {e}") from e
                    # If greeting message is set
                    if greeting_message:
                        # Send the greeting message to the frontend for display
                        await websocket.send_json({
                            "type": "transcript",
                            "speaker": "assistant",
                            "text": greeting_message
                        })
                        # Flag to prevent greeting from being interrupted by speaker echo or tts leakage
                        session.ignore_barge_in_once = True
                        try:
                            # A task, so that an STT failure can cut it short.
                            greeting_task = asyncio.create_task(
                                audio_manager.stream_text(
                                    websocket,
                                    greeting_message,
                                    session
                                )
                            )
                            if stt_failure:
                                greeting_task.cancel()
                            await asyncio.wait({greeting_task})
                            if not greeting_task.cancelled():
                                greeting_task.result()      # raises TTS errors
                        except ProviderPermanentError as e:
                            # No point starting a voice session that cannot speak.
                            await agent.report_permanent_failure(websocket, e)
                            agent.reset_session_ended()
                            conversation_started = False
                            # STT may have failed too; this session is over either way.
                            stt_failure = None
                            stt_starting = False
                            early_audio_buffer.clear()
                            try:
                                await _stop_stt_and_wait()
                            except Exception:
                                pass
                            vad_manager.reset()
                            vad_buffer.clear()
                            stt_send_buffer.clear()
                            session.reset_session()
                            await websocket.send_json({"type": "session_ended"})
                            continue
                        except TTSError as e:
                            session.tts_failures += 1
                            logger.error(
                                "%s [Router] Greeting TTS failed: %s",
                                log_prefix,
                                e,
                            )

                            if (
                                websocket.client_state == WebSocketState.CONNECTED
                                and websocket.application_state == WebSocketState.CONNECTED
                            ):
                                try:
                                    await websocket.send_json({
                                        "type": "tts_error",
                                        "message": (
                                            "Unable to play the greeting. "
                                            "You can still start speaking."
                                        ),
                                    })
                                except Exception:
                                    logger.warning(
                                        "%s [Router] Could not send greeting TTS error; "
                                        "the WebSocket may be closing.",
                                        log_prefix,
                                    )
                    greeting_task = None
                    if stt_failure:           # reported while the greeting played
                        await _end_session_for_stt_failure()
                        continue
                    try:
                        # Send a greeting_done message to the frontend to indicate that the greeting has finished playing
                        await websocket.send_json({"type": "greeting_done"})
                    except Exception as e:
                        raise WebSocketError(f"Failed to send greeting_done: {e}") from e
                    
                    
                    # Wait for STT provider to be ready before accepting audio
                    wait_attempts = 0
                    while not session.stt_provider.is_ready and not stt_failure:
                        stream_task = getattr(session.stt_provider, "_stream_task", None)
                        if stream_task is not None and stream_task.done():
                            logger.error(
                                "%s STT stream ended before becoming ready",
                                log_prefix,
                            )
                            break
                        await asyncio.sleep(0.05)
                        wait_attempts += 1
                        # Timeout protection .05 * 300 = 15 secs
                        if wait_attempts > 300:
                            logger.error(
                                "%s STT never became ready",
                                log_prefix,
                            )
                            break
                    if stt_failure:
                        await _end_session_for_stt_failure()
                        continue
                    stt_starting = False
                    if not session.stt_provider.is_ready:
                        logger.error(
                            "%s [Router] STT connection failed.",
                            log_prefix,
                        )
                        conversation_started = False
                        early_audio_buffer.clear()
                        try:
                            await _stop_stt_and_wait()
                        except Exception:
                            pass
                        await websocket.send_json({
                            "type": "provider_error",
                            "retryable": True,
                            "message": "Could not connect to the speech-to-text service",
                        })
                        vad_manager.reset()
                        vad_buffer.clear()
                        stt_send_buffer.clear()
                        session.reset_session()
                        continue
                    # Previously stored user audio before the STT provider became ready
                    if early_audio_buffer:
                        logger.info(
                            "%s Replaying %d buffered audio chunks",
                            log_prefix,
                            len(early_audio_buffer),
                        )
                        # Replay the buffered audio to the STT provider now that it is ready
                        for buffered_bytes in early_audio_buffer:
                            await send_audio_to_stt(buffered_bytes)
                        early_audio_buffer.clear()
                        logger.info(
                            "%s Early audio replay complete",
                            log_prefix,
                        )
                    # Set the flag to start accepting audio for STT and update session state
                    stt_accepting = True
                    session.set_state("listening")
                    logger.info(
                        "%s STT provider ready",
                        log_prefix,
                    )

                    try:
                        # Send a listening_ready message to the frontend to indicate that the system is ready to accept user input
                        await websocket.send_json({"type": "listening_ready"})
                    except Exception as e:
                        raise WebSocketError(f"Failed to send listening_ready: {e}") from e
                
                # User clicks stop. Stops the session and cleans up resources.
                elif data.get("type") == "stop":
                    logger.info(
                        "%s Stop requested by frontend",
                        log_prefix,
                    )

                    # Prevent new audio, transcripts and reconnect attempts.
                    session_stopping = True
                    stt_accepting = False
                    conversation_started = False

                    _log_and_reset_barge_in_rms("session_stopped")
                    
                    # Cancel active transcript/LLM/TTS processing first.
                    for task in transcript_tasks:
                        task.cancel()

                    if transcript_tasks:
                        await asyncio.gather(
                            *transcript_tasks,
                            return_exceptions=True,
                        )
                        transcript_tasks.clear()

                    # Cancel pending ForceEndpoint operations.
                    for task in endpoint_tasks:
                        task.cancel()

                    if endpoint_tasks:
                        await asyncio.gather(
                            *endpoint_tasks,
                            return_exceptions=True,
                        )
                        endpoint_tasks.clear()

                    # Cancel any pending STT reconnect operations.
                    for task in reconnect_tasks:
                        task.cancel()

                    if reconnect_tasks:
                        await asyncio.gather(
                            *reconnect_tasks,
                            return_exceptions=True,
                        )
                        reconnect_tasks.clear()

                    # Cancel active TTS.
                    try:
                        await agent._cancel_tts(
                            websocket,
                            send_stop_audio=True,
                            reason="session_stopped"
                        )
                    except Exception:
                        logger.exception(
                            "%s Failed to cancel TTS during Stop",
                            log_prefix,
                        )

                    # Stop STT and wait for its streaming task to finish.
                    try:
                        await _stop_stt_and_wait()
                    except Exception:
                        logger.exception(
                            "%s Failed to stop STT during Stop",
                            log_prefix,
                        )
                        raise

                    # Reset buffers and VAD.
                    vad_manager.reset()
                    vad_buffer.clear()
                    stt_send_buffer.clear()
                    early_audio_buffer.clear()

                    pending_speech_end_times.clear()
                    pending_final_transcripts.clear()

                    barge_in_speech_frames = 0
                    endpoint_speech_frames = 0
                    barge_in_confirmed = False
                    ducked = False
                    endpoint_owed = False
                    reply_speech_end_time = 0.0
                    held_prefix = ""
                    stt_failure = None
                    stt_failures = 0
                    stt_starting = False

                    # Reset session only after outstanding processing has stopped.
                    session.reset_session()
                    agent.reset_session_ended()

                    logger.info(
                        "%s Voice session stopped; browser WebSocket remains open",
                        log_prefix,
                    )

                    # Remain in the receive loop for another Start request.
                    session_stopping = False
                    continue
                
                # User interrupts the assistant while it is speaking. Stops TTS and resets VAD and buffers.
                # elif data.get("type") == "interrupt":
                #     logger.info(
                #         "%s [BARGE-IN] Interrupt received",
                #         log_prefix,
                #     )
                #     await agent._cancel_tts(websocket, send_stop_audio=True)
                #     vad_manager.reset()
                #     vad_buffer.clear()
                #     stt_send_buffer.clear()
                #     session.set_state("listening")
                    
                #     # This handles cases where STT websocket closed during interrupt.
                #     if not session.stt_provider.is_listening or not session.stt_provider.is_ready:
                #         session.stt_provider.start_streaming(
                #             on_transcript=on_transcript,
                #             on_error=on_error,
                #         )
                #         # Timeout of 3 seconds for STT to be ready after an interrupt
                #         for _ in range(60):
                #             if session.stt_provider.is_ready:
                #                 break
                #             await asyncio.sleep(0.05)

        except WebSocketDisconnect:
            logger.info(
                "%s WebSocket disconnected",
                log_prefix,
            )

        finally:
            logger.info(
                "%s Cleaning up session resources",
                log_prefix,
            )
            for t in (idle_task, warmup_task, validation_task):
                t.cancel()
            await asyncio.gather(idle_task, warmup_task, validation_task,
                                 return_exceptions=True)
            _log_and_reset_barge_in_rms("session_cleanup")
            stt_accepting = False
            session_stopping = True
            conversation_started = False
            held_prefix = ""
            
            # Cancel outstanding transcript/LLM/TTS processing tasks.
            for task in transcript_tasks:
                task.cancel()

            if transcript_tasks:
                await asyncio.gather(
                    *transcript_tasks,
                    return_exceptions=True,
                )
                transcript_tasks.clear()
                
            # Cancel any normal-response TTS task before closing the WebSocket.
            # Do not try to send clear_audio during cleanup.
            try:
                await agent._cancel_tts(
                    websocket,
                    send_stop_audio=False,
                    reason="disconnect",
                )
            except Exception:
                logger.exception(
                    "%s Failed to cancel TTS during cleanup",
                    log_prefix,
                )
            
            # Cancel and await outstanding endpoint tasks.
            if endpoint_tasks:
                logger.info(
                    "%s Cancelling %d pending endpoint tasks",
                    log_prefix,
                    len(endpoint_tasks),
                )

                for task in endpoint_tasks:
                    task.cancel()

                await asyncio.gather(
                    *endpoint_tasks,
                    return_exceptions=True,
                )

                endpoint_tasks.clear()
                
            # Cancel outstanding reconnect tasks.
            for task in reconnect_tasks:
                task.cancel()

            if reconnect_tasks:
                await asyncio.gather(
                    *reconnect_tasks,
                    return_exceptions=True,
                )
                reconnect_tasks.clear()
            vad_manager.reset()
            vad_buffer.clear()
            stt_send_buffer.clear()
            pending_speech_end_times.clear()
            pending_final_transcripts.clear()
            try:
                await _stop_stt_and_wait()
            except Exception:
                logger.exception(
                    "%s Failed to stop STT during cleanup",
                    log_prefix,
                )
                raise
            session.reset_session()
            if websocket.client_state != WebSocketState.DISCONNECTED:
                await websocket.close()

    return router


