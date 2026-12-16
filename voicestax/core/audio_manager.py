# Summary: This module manages TTS audio generation and streaming for voice sessions.
# It coordinates chunked audio delivery over WebSocket, STT muting during playback,
# cancellation handling, and format conversion for browser playback.

import base64
import asyncio
import time
import threading
from dataclasses import dataclass, field
from typing import Optional
from voicestax.providers.stt.base import BaseSTTProvider
from voicestax.providers.tts.base import BaseTTSProvider
from voicestax.utils.exceptions import TTSError, AudioProcessingError, WebSocketError
from voicestax.utils.logger import logger


@dataclass
class _TTSRun:
    """Per-response state that used to live in stream_text's local variables."""
    response_id: object
    turn_latency: object
    tts_generation: int
    is_pcm: bool
    first_chunk_sent_time: float = 0.0
    pcm_bytes_sent: int = 0
    spoken_text: list = field(default_factory=list)
    audio_chunks: list = field(default_factory=list)   # mp3 only

@dataclass
class _Synthesis:
    """One TTS request that is already running in a worker thread."""
    text: str
    queue: asyncio.Queue
    stop: threading.Event
    producer: object

class AudioManager:
    """Manages TTS audio generation and streaming over WebSocket."""

    # Target size of each PCM WebSocket message (~200 ms at 24 kHz, 16-bit mono).
    PCM_MESSAGE_BYTES = 9600
    # Playback lead time the browser client adds before starting PCM audio.
    CLIENT_PREBUFFER_SECONDS = 0.15

    def __init__(self, tts_client: BaseTTSProvider, stt_client: BaseSTTProvider):
        self.tts_client = tts_client
        self.stt_client = stt_client

    # Check if the current TTS session has been cancelled due to barge-in or other conditions.
    def _is_cancelled(self, session, response_id):
        # Determine if the TTS session should be cancelled based on the session state and response ID.
        cancelled = (
            session.cancel_event.is_set()
            or not session.is_speaking
            or response_id != session.current_response_id
        )

        if cancelled:
            logger.info(
                "%s TTS cancelled: response_id=%s current_response_id=%s",
                session.log_prefix(),
                response_id,
                session.current_response_id,
            )

        return cancelled
    
    
    def _calculate_word_delay(
        self,
        audio_bytes: bytes,
        sample_rate: int = 24000,
        channels: int = 1,
        sample_width: int = 2,
        text: str = ""
    ) -> int:
        """
        Approximate per-word delay in milliseconds for streaming TTS audio.
        """
        if not text or not audio_bytes:
            return 0

        duration_sec = len(audio_bytes) / (sample_rate * channels * sample_width)
        words = text.split()
        return int((duration_sec * 1000) / max(len(words), 1))
    
    def _pcm_duration_seconds(self, pcm_bytes: int, sample_width: int = 2) -> float:
        """Playback duration of mono PCM audio, using the rate from e.g. 'pcm_24000'."""
        output_format = str(getattr(self.tts_client, "output_format", "") or "")

        try:
            sample_rate = int(output_format.split("_")[1])
        except (IndexError, ValueError):
            sample_rate = 24000

        return pcm_bytes / (sample_rate * sample_width)

    # Stream text to the client via WebSocket, handling TTS generation, chunking, and STT muting.
    async def stream_text(self, websocket, text: str, session):
        # Ignore empty messages
        if not text.strip():
            return
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(text)
        q.put_nowait(None)
        await self.stream_text_from_queue(websocket, q, session)
        
    def _start_run(self, session) -> _TTSRun:
        session.tts_generation += 1
        run = _TTSRun(
            response_id=session.current_response_id,
            turn_latency=session.current_turn_latency,
            tts_generation=session.tts_generation,
            is_pcm=str(getattr(self.tts_client, "output_format", "") or "")
            .lower().startswith("pcm_"),
        )
        
        session.is_speaking = True
        session.tts_start_time = time.perf_counter()
        session.tts_first_chunk_time = 0.0
        
        logger.info(
            "%s [TTS] Started response_id=%s format=%s",
            session.log_prefix(),
            run.response_id,
            getattr(self.tts_client, "output_format", None),
        )
        
        # STT stays open during playback: barge-in is decided from the words STT
        # hears, and the assistant's own echo is filtered out by text matching.
        session.echo_ref.clear()
        return run
    
    async def stream_text_from_queue(self, websocket,
                                     queue: asyncio.Queue,
                                     session,
                                     on_start=None):
        # Wait for the first chunk BEFORE muting STT or setting is_speaking,
        # otherwise the LLM wait would look like "assistant speaking" to barge-in.
        first = await queue.get()
        if first is None:
            return

        run = self._start_run(session)
        if on_start:    # called when audio is about to start
            on_start()

        # Synthesis runs one chunk ahead of sending: at most 2 requests in
        # flight (one being sent, one prefetching).
        slots = asyncio.Semaphore(2)
        ready: asyncio.Queue = asyncio.Queue()
        started: list[_Synthesis] = []

        async def _feeder():
            text = first
            while text is not None:
                if text.strip():
                    session.echo_ref.add_text(text)
                    await slots.acquire()
                    synth = self._start_synthesis(text, session)
                    started.append(synth)
                    ready.put_nowait(synth)
                text = await queue.get()
            ready.put_nowait(None)

        feeder = asyncio.create_task(_feeder())
        try:
            try:
                await websocket.send_json({"type": "clear_audio"})
            except Exception as e:
                raise WebSocketError(f"Failed to send clear_audio message: {e}") from e

            while True:
                synth = await ready.get()
                if synth is None:
                    break
                try:
                    ok = await self._send_synthesis(websocket, synth, session, run)
                finally:
                    slots.release()
                if not ok:
                    return                      # cancelled by barge-in

            await self._send_completion(websocket, session, run)

        except asyncio.CancelledError:
            logger.info("%s [TTS] stream_text task cancelled", session.log_prefix())
            raise
        except TTSError:
            raise
        except Exception as e:
            logger.error("%s [TTS ERROR]: %s", session.log_prefix(), e)
            raise TTSError(f"TTS streaming failed: {e}") from e
        finally:
            feeder.cancel()
            for s in started:
                s.stop.set()                    # stop any prefetched request
            await asyncio.gather(feeder, return_exceptions=True)
            await self._release(session, run)

    def _start_synthesis(self, text: str, session) -> _Synthesis:
        """Start synthesizing `text` in a worker thread right away.
        Audio lands in the returned queue; nothing is sent to the client here."""
        loop = asyncio.get_running_loop()
        chunk_queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        t0 = time.perf_counter()

        def _iterate():
            response = None
            try:
                response = self.tts_client.stream_tts(text=text)
                first_seen = False
                for chunk in response:
                    if stop.is_set():
                        break
                    if not first_seen:
                        first_seen = True
                        logger.info(
                            "%s [TTS TIMING] First chunk yielded by TTS: %.2f ms after chunk start",
                            session.log_prefix(), (time.perf_counter() - t0) * 1000,
                        )
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk)
            except Exception as e:
                logger.error("%s [TTS] TTS iteration failed: %s", session.log_prefix(), e)
                loop.call_soon_threadsafe(chunk_queue.put_nowait, e)
            finally:
                close = getattr(response, "close", None)
                if stop.is_set() and callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

        producer = loop.run_in_executor(None, _iterate)
        return _Synthesis(text=text, queue=chunk_queue, stop=stop, producer=producer)

    async def speak_chunk(self, websocket, text: str,
                          session, run: _TTSRun) -> bool:
        """Synthesize one chunk and send its audio. Returns False if cancelled."""
        if not text.strip():
            return True
        synth = self._start_synthesis(text, session)
        return await self._send_synthesis(websocket, synth, session, run)

    async def _send_synthesis(self, websocket, synth: _Synthesis,
                              session, run: _TTSRun) -> bool:
        """Send the audio of an already-started synthesis. False if cancelled."""
        text = synth.text
        chunk_queue = synth.queue
        stop = synth.stop
        producer = synth.producer

        pending_item, has_pending = None, False
        remainder = b""        # per chunk: a dangling byte at stream end is dropped

        try:
            while True:
                if has_pending:
                    chunk, has_pending = pending_item, False
                else:
                    chunk = await chunk_queue.get()

                # Coalesce already-queued PCM into larger messages (as before).
                if run.is_pcm and isinstance(chunk, (bytes, bytearray)):
                    combined = bytearray(remainder)
                    combined.extend(chunk)
                    while len(combined) < self.PCM_MESSAGE_BYTES:
                        try:
                            nxt = chunk_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if not isinstance(nxt, (bytes, bytearray)):
                            pending_item, has_pending = nxt, True
                            break
                        combined.extend(nxt)
                    if len(combined) % 2:
                        remainder = bytes(combined[-1:])
                        del combined[-1:]
                    else:
                        remainder = b""
                    if not combined:
                        continue
                    chunk = bytes(combined)

                if isinstance(chunk, Exception):
                    # Keep the provider's error type (e.g. TTSPermanentError)
                    # so the agent can tell permanent from temporary failures.
                    if isinstance(chunk, TTSError):
                        raise chunk
                    raise TTSError(f"TTS provider failed: {chunk}") from chunk
                if chunk is None:
                    break

                now = time.perf_counter()
                if session.tts_first_chunk_time == 0.0:       # first chunk of the whole response
                    session.tts_first_chunk_time = now
                    tts_latency = (now - session.tts_start_time) * 1000
                    logger.info("%s [TTS TIMING] First chunk received from queue: %.2f ms after TTS start",
                                session.log_prefix(), tts_latency)
                    session.record_latency("tts_latency", round(tts_latency, 2))

                if self._is_cancelled(session, run.response_id):
                    logger.info("%s [TTS] Barge-in detected mid-stream — aborting", session.log_prefix())
                    return False

                if not run.is_pcm:
                    run.audio_chunks.append(chunk)
                try:
                    encoded_audio = base64.b64encode(chunk).decode()
                except Exception as e:
                    raise AudioProcessingError(f"Failed to encode audio chunk: {e}") from e

                try:
                    await websocket.send_json({
                        "type": "audio_chunk",
                        "audio": encoded_audio,
                        "encoding": "pcm_s16le" if run.is_pcm else "mp3",
                        "response_id": run.response_id,
                    })
                except Exception as e:
                    raise WebSocketError(
                        f"Failed to send audio chunk ({type(e).__name__}): {e!r}"
                    ) from e

                sent_at = time.perf_counter()
                if run.first_chunk_sent_time == 0.0:
                    run.first_chunk_sent_time = sent_at
                    session.reply_audio_sent = True
                    session.tts_failures = 0          # TTS is working
                    session.reply_start_speech_segment = (
                        session.user_speech_segment if session.user_is_speaking else -1
                    )
                    tl = run.turn_latency
                    if tl is not None and tl.get("_speech_end_time"):
                        total = (sent_at - tl["_speech_end_time"]) * 1000
                        session.record_latency("total_turn_latency", round(total, 2))
                        logger.info("%s [LATENCY] Total turn latency: %.2f ms",
                                    session.log_prefix(), total)
                run.pcm_bytes_sent += len(chunk)
        finally:
            stop.set()          # tells the TTS worker thread to stop pulling audio

        await producer
        run.spoken_text.append(text.strip())
        return True

    async def _send_completion(self, websocket, session, run: _TTSRun):
        """Words + complete event + wait for client playback (was steps 2-5)."""
        if self._is_cancelled(session, run.response_id):
            logger.info("%s [TTS] Cancelled before complete — aborting", session.log_prefix())
            return

        full_text = " ".join(run.spoken_text)
        words = full_text.split()

        if run.is_pcm:
            for i, word in enumerate(words):
                if self._is_cancelled(session, run.response_id):
                    return
                try:
                    await websocket.send_json({"type": "word", "word": word, "index": i,
                                               "total": len(words), "response_id": run.response_id})
                except Exception as e:
                    raise WebSocketError(f"Failed to send word (PCM): {e}") from e
            try:
                await websocket.send_json({"type": "complete", "full_text": full_text,
                                           "response_id": run.response_id, "encoding": "pcm_s16le"})
            except Exception as e:
                raise WebSocketError(f"Failed to send complete message: {e}") from e

            remaining = (run.first_chunk_sent_time
                         + self._pcm_duration_seconds(run.pcm_bytes_sent)
                         + self.CLIENT_PREBUFFER_SECONDS
                         - time.perf_counter())
            if remaining > 0:
                await asyncio.sleep(remaining)
        else:
            try:
                await websocket.send_json({"type": "complete", "full_text": full_text,
                                           "response_id": run.response_id, "encoding": "mp3"})
            except Exception as e:
                raise WebSocketError(f"Failed to send complete message: {e}") from e
            try:
                delay_ms = self._calculate_word_delay(b"".join(run.audio_chunks), text=full_text)
            except Exception as e:
                raise AudioProcessingError(f"Failed to process audio for timing: {e}") from e
            for i, word in enumerate(words):
                if self._is_cancelled(session, run.response_id):
                    return
                try:
                    await websocket.send_json({"type": "word", "word": word, "index": i,
                                               "total": len(words), "response_id": run.response_id})
                except Exception as e:
                    raise WebSocketError(f"Failed to send word timing: {e}") from e
                await asyncio.sleep(delay_ms / 1000)

        session.ignore_barge_in_once = True      # only on natural completion
        logger.info("%s [TTS] completed", session.log_prefix())

    def output_sample_rate(self) -> Optional[int]:
        """Sample rate of the TTS output if it is raw PCM (e.g. 'pcm_24000'), else None."""
        output_format = str(getattr(self.tts_client, "output_format", "") or "").lower()
        if not output_format.startswith("pcm_"):
            return None
        try:
            return int(output_format.split("_")[1])
        except (IndexError, ValueError):
            return None

    async def play_pcm_clip(self, websocket, session, pcm: bytes) -> None:
        """Send pre-recorded PCM16 audio to the client and wait until it has played.

        Used when TTS itself is unavailable, so it does not call the TTS provider
        and ignores barge-in: the clip is short and the session ends right after.
        """
        response_id = session.current_response_id
        for start in range(0, len(pcm), self.PCM_MESSAGE_BYTES):
            await websocket.send_json({
                "type": "audio_chunk",
                "audio": base64.b64encode(pcm[start:start + self.PCM_MESSAGE_BYTES]).decode(),
                "encoding": "pcm_s16le",
                "response_id": response_id,
            })
        started = time.perf_counter()
        await websocket.send_json({"type": "complete", "full_text": "",
                                   "response_id": response_id, "encoding": "pcm_s16le"})
        remaining = (started + self._pcm_duration_seconds(len(pcm))
                     + self.CLIENT_PREBUFFER_SECONDS - time.perf_counter())
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _release(self, session, run: _TTSRun):
        if run.response_id == session.current_response_id:
            session.is_speaking = False
        session.last_reply_end_time = time.monotonic()
