"""
ChatEngine manages conversation history, builds LLM message payloads,
streams responses, and stops early when a session interrupt is requested.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from voicestax.schemas.llm_schemas import LLMResponse
from voicestax.utils.exceptions import LLMError, ProviderPermanentError
from voicestax.utils.logger import logger
from voicestax.utils.text_processing import matches_phrase


class ChatEngine:
    """Manage conversation history and interact with an LLM provider."""

    UNPARSEABLE_RESPONSE = (
        "Sorry, I didn't catch that properly. Could you say it again?"
    )

    # Keys under which models sometimes nest the real payload,
    # e.g. tool-call style {"name": "assistant", "arguments": {...}}.
    _WRAPPER_KEYS = ("arguments", "parameters", "args", "input", "output", "content")

    @classmethod
    def _find_response_payload(cls, value: Any, depth: int = 0) -> dict | None:
        """Return the first nested dict that contains a "response" field."""

        if depth > 4:
            return None

        # Tool-call arguments are often a JSON-encoded string.
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return None

        if not isinstance(value, dict):
            return None

        if isinstance(value.get("response"), str):
            return value

        for key in cls._WRAPPER_KEYS:
            if key in value:
                found = cls._find_response_payload(value[key], depth + 1)
                if found is not None:
                    return found

        return None

    @classmethod
    def _recover_structured_response(cls, raw: str) -> LLMResponse | None:
        """Best-effort extraction of an LLMResponse from malformed model output."""

        start = raw.find("{")
        end = raw.rfind("}")

        if start == -1 or end <= start:
            return None

        payload = cls._find_response_payload(raw[start : end + 1])

        if payload is None or not payload["response"].strip():
            return None

        intent = payload.get("intent")
        if intent not in LLMResponse.model_fields["intent"].annotation.__args__:
            intent = "conversation"

        return LLMResponse(intent=intent, response=payload["response"].strip())
    
    
    @classmethod
    def _recover_labeled_response(cls, raw: str) -> LLMResponse | None:
        """Recover responses formatted as 'Intent: ...\\nResponse: ...'."""

        import re

        match = re.search(
            r"^\s*Intent\s*:\s*(conversation|clarification|"
            r"end_conversation|human_handoff)\s*"
            r"\n\s*Response\s*:\s*(.*?)\s*$",
            raw,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if not match:
            return None

        intent = match.group(1).lower()
        response = match.group(2).strip()

        # Remove a matching pair of surrounding quotes only.
        if (
            len(response) >= 2
            and response[0] == response[-1]
            and response[0] in {'"', "'"}
        ):
            response = response[1:-1].strip()

        if not response:
            return None

        return LLMResponse(intent=intent, response=response)


    def __init__(
        self,
        llm_client,
        max_history: int = 12,
    ):
        # If max_history is too small, the conversation may be cut off too early
        # So 6 user assistant message pairs are kept
        if max_history < 2:
            raise ValueError(
                "max_history must be at least 2"
            )

        self.llm_client = llm_client
        self.max_history = max_history

    def _trim_history(
        self,
        history: list[dict[str, Any]],
    ) -> None:
        """
        Keep the most recent complete conversation turns.

        A turn normally consists of one user message and one assistant
        message. The system message is not stored in conversation history.
        """

        if len(history) <= self.max_history:
            return

        trimmed = history[-self.max_history :]

        # Avoid starting with an orphan assistant message.
        if trimmed and trimmed[0].get("role") == "assistant":
            trimmed = trimmed[1:]

        history[:] = trimmed

    def _parse_structured(
        self,
        raw: str,
        session,
    ) -> LLMResponse | None:
        """Return an LLMResponse if the model produced a usable intent/response."""

        try:
            parsed = LLMResponse.model_validate_json(raw)

            logger.info(
                "%s [LLM] Structured response parsed successfully: "
                "intent=%s",
                session.log_prefix(),
                parsed.intent,
            )
            return parsed

        except Exception:
            pass

        # Recover the object when the model wrapped it, e.g. a tool-call
        # shape {"name": ..., "arguments": {...}}, markdown fences, or
        # a labeled "Intent: ... Response: ..." reply.
        parsed = self._recover_structured_response(raw)

        if parsed is None:
            parsed = self._recover_labeled_response(raw)

        if parsed is not None:
            logger.info(
                "%s [LLM] Recovered structured response "
                "from malformed output: intent=%s",
                session.log_prefix(),
                parsed.intent,
            )

        return parsed

    async def _retry_for_json(
        self,
        messages: list[dict[str, str]],
        bad_reply: str,
        session,
    ) -> LLMResponse | None:
        """Ask the model once to reformat its previous reply as JSON.

        The correction turns are only sent with this request; they are
        never stored in the conversation history.
        """

        if not bad_reply.strip():
            return None

        retry_messages = [
            *messages,
            {"role": "assistant", "content": bad_reply},
            {
                "role": "user",
                "content": (
                    "Your last reply was not in the required format. "
                    "Resend it as exactly one JSON object with the fields "
                    '"intent" and "response" and nothing else. Keep the '
                    'same wording in "response".'
                ),
            },
        ]

        logger.info(
            "%s [LLM] Retrying once to obtain JSON output",
            session.log_prefix(),
        )

        try:
            retry_raw, _ = await self._stream_response(
                messages=retry_messages,
                session=session,
            )
        except Exception as exc:
            logger.warning(
                "%s [LLM] JSON retry failed: %s",
                session.log_prefix(),
                exc,
            )
            return None

        return self._parse_structured(retry_raw, session)

    @staticmethod
    def _keyword_intent(user_text: str, settings) -> str:
        """Guess an intent from the user's own words (no LLM involved)."""

        if not settings.intent_keyword_fallback:
            return "conversation"

        # Only short messages: avoids ending a call because of e.g.
        # "I said goodbye to my dog yesterday".
        max_words = settings.intent_keyword_max_words

        if matches_phrase(user_text, settings.human_handoff_phrases, max_words):
            return "human_handoff"

        if matches_phrase(user_text, settings.end_conversation_phrases, max_words):
            return "end_conversation"

        return "conversation"
    
    @staticmethod
    def _extract_provider_error(exc):
        """Extract API error details from an exception or its causes."""

        current = exc
        visited = set()

        while current is not None and id(current) not in visited:
            visited.add(id(current))

            body = getattr(current, "body", None)

            if isinstance(body, dict):
                error = body.get("error")

                details = error if isinstance(error, dict) else body

                error_code = (
                    details.get("code")
                    or body.get("code")
                )

                failed_generation = details.get(
                    "failed_generation"
                )

                if failed_generation is None:
                    failed_generation = body.get(
                        "failed_generation"
                    )

                if error_code or failed_generation is not None:
                    return error_code, failed_generation, body

            current = (
                current.__cause__
                or current.__context__
            )

        return None, None, None


    def _fallback_response(
        self,
        raw: str,
        user_text: str,
        session,
    ) -> LLMResponse:
        """Build a response from non-JSON model output."""

        if raw.lstrip().startswith(("{", "[")):
            # Never speak raw JSON to the user.
            return LLMResponse(
                intent="conversation",
                response=self.UNPARSEABLE_RESPONSE,
            )

        intent = self._keyword_intent(user_text, session.settings)

        logger.warning(
            "%s [LLM] Using plain-text reply with keyword intent=%s",
            session.log_prefix(),
            intent,
        )

        return LLMResponse(intent=intent, response=raw.strip())

    def _build_messages(
        self,
        session,
    ) -> list[dict[str, str]]:
        """Build the system message plus conversation history."""

        system_prompt = session.settings.llm_system_prompt
        
        logger.info(
            "%s [LLM] System prompt contains json=%s",
            session.log_prefix(),
            "json" in system_prompt.lower(),
        )

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            *session.conversation_history,
        ]

    async def _stream_response(
        self,
        messages: list[dict[str, str]],
        session,
        disable_json_mode: bool = False,
        speech=None
    ) -> tuple[str, float | None]:
        """
        Execute the synchronous provider stream in a worker thread.

        Returns:
            A tuple containing the complete response and LLM TTFT in ms.
        """

        def consume_stream() -> tuple[str, float | None]:
            full_response = ""
            first_token_latency = None

            # Start timing immediately before requesting the stream.
            request_start = time.perf_counter()

            if disable_json_mode:
                fallback_stream = getattr(
                    self.llm_client,
                    "stream_chat_without_json_mode",
                    None,
                )

                if not callable(fallback_stream):
                    raise LLMError(
                        "LLM provider does not support retry without JSON mode"
                    )

                stream = fallback_stream(messages=messages)

            else:
                stream = self.llm_client.stream_chat(
                    messages=messages
                )

            for chunk in stream:
                if session.cancel_event.is_set():
                    logger.info(
                        "%s [LLM] Streaming interrupted by barge-in",
                        session.log_prefix(),
                    )
                    break

                try:
                    choices = chunk.choices

                    if not choices:
                        continue

                    delta = choices[0].delta

                    if delta and delta.content:
                        # Record only the first non-empty content chunk.
                        if first_token_latency is None:
                            first_token_latency = round(
                                (time.perf_counter() - request_start) * 1000,
                                2,
                            )

                        full_response += delta.content
                        if speech:
                            speech.push_token(delta.content) 

                except (AttributeError, IndexError, TypeError) as exc:
                    logger.warning(
                        "%s [LLM] Ignoring malformed stream chunk: %s",
                        session.log_prefix(),
                        exc,
                    )
            if speech is not None and not session.cancel_event.is_set():
                speech.flush()                              
            return full_response, first_token_latency

        system_prompt = next(
            (
                message["content"]
                for message in messages
                if message.get("role") == "system"
            ),
            "",
        )

        logger.debug(
            "%s [LLM] Request check: system_prompt_has_json=%s, "
            "system_prompt_start=%r",
            session.log_prefix(),
            "json" in system_prompt.lower(),
            system_prompt[:250],
        )

        return await asyncio.to_thread(consume_stream)

    async def get_intent_and_response(self, 
                                      user_text: str, 
                                      session, 
                                      speech=None) -> LLMResponse:
        try:
            return await self._get_intent_and_response(user_text, 
                                                       session, speech)
        finally:
            if speech is not None:
                speech.close()

    async def _get_intent_and_response(
        self,
        user_text: str,
        session,
        speech=None
    ) -> LLMResponse:
        """
        Generate an intent and response using one LLM call.

        The provider must implement:

            stream_chat(messages=messages)

        The provider should return an iterable of streaming chunks.
        """

        if not user_text or not user_text.strip():
            raise LLMError(
                "User text cannot be empty"
            )

        history = session.conversation_history

        user_message = {
            "role": "user",
            "content": user_text.strip(),
        }
        
        # Add user message to session history before sending to LLM
        history.append(user_message)
        self._trim_history(history)

       # Build the full message payload including system prompt and conversation history
        messages = self._build_messages(session)

        full_response = ""
        interrupted = False

        # Record the time when the LLM request starts for latency metrics
        session.llm_start_time = time.perf_counter()

        logger.info(
            "%s [LLM] Sending request: messages=%d",
            session.log_prefix(),
            len(messages),
        )
        
        llm_ttft = None

        try:
            # Stream the response from the LLM provider in a separate thread to avoid blocking the event loop.
            full_response, llm_ttft = await self._stream_response(
                messages=messages,
                session=session,
                speech=speech,
            )
            
            # Check if the session was interrupted during streaming (e.g., by barge-in).
            interrupted = session.cancel_event.is_set()       
        except Exception as exc:

            error_code, failed_generation, error_body = (
                self._extract_provider_error(exc)
            )

            # Targeted recovery for Groq JSON validation failures
            # where Groq rejected the request without returning
            # a usable failed_generation.
            if (
                error_code == "json_validate_failed"
                and not (
                    isinstance(failed_generation, str)
                    and failed_generation.strip()
                )
                and not session.cancel_event.is_set()
            ):
                logger.warning(
                    "%s [LLM] Groq error details: code=%s, status=%s, "
                    "failed_generation_length=%d",
                    session.log_prefix(),
                    error_code,
                    getattr(exc, "status_code", None),
                    len(failed_generation)
                        if isinstance(failed_generation, str)
                        else 0,
                )
                logger.warning(
                    "%s [LLM] Groq JSON validation failed "
                    "with empty generation. Retrying once "
                    "without strict JSON mode.",
                    session.log_prefix(),
                )

                try:
                    full_response, llm_ttft = (
                        await self._stream_response(
                            messages=messages,
                            session=session,
                            disable_json_mode=True
                        )
                    )

                    interrupted = session.cancel_event.is_set()

                except ProviderPermanentError:
                    if history and history[-1] is user_message:
                        history.pop()
                    raise

                except Exception as retry_exc:
                    logger.error(
                        "%s [LLM] Retry without JSON mode failed: "
                        "%s: %s",
                        session.log_prefix(),
                        type(retry_exc).__name__,
                        retry_exc,
                    )

                    if history and history[-1] is user_message:
                        history.pop()

                    raise LLMError(
                        f"LLM recovery retry failed: {retry_exc}"
                    ) from retry_exc

            elif (
                isinstance(failed_generation, str)
                and failed_generation.strip()
                and not session.cancel_event.is_set()
            ):
                logger.warning(
                    "%s [LLM] Recovering plain-text generation "
                    "after provider JSON validation failure",
                    session.log_prefix(),
                )

                full_response = failed_generation.strip()
                interrupted = False

            else:
                # Remove the user message because the request failed.
                if history and history[-1] is user_message:
                    history.pop()

                if error_body:
                    logger.error(
                        "%s [LLM] Error details: %s",
                        session.log_prefix(),
                        error_body,
                    )

                logger.error(
                    "%s [LLM ERROR] Request failed: %s: %s",
                    session.log_prefix(),
                    type(exc).__name__,
                    exc,
                )

                if isinstance(exc, ProviderPermanentError):
                    raise                     # keep the type: the agent ends the session

                raise LLMError(
                    f"LLM request failed: {exc}"
                ) from exc

        finally:
            # Record the time when the LLM request ends for latency metrics
            session.llm_end_time = time.perf_counter()

            # Calculate the latency in milliseconds and record it in the session's latency metrics.
            llm_latency = (
                session.llm_end_time
                - session.llm_start_time
            ) * 1000

            session.record_latency(
                "llm_latency",
                round(llm_latency, 2),
            )
            if llm_ttft is not None:
                session.record_latency(
                    "llm_ttft",
                    llm_ttft,
                )

                logger.info(
                    "%s [LLM] Time to first token: %.2f ms",
                    session.log_prefix(),
                    llm_ttft,
                )

            logger.info(
                "%s [LLM] Stream finished: chars=%d latency=%.2f ms",
                session.log_prefix(),
                len(full_response),
                llm_latency,
            )
        
        # Handle interrupted or empty responses, and parse the structured response if available.
        if interrupted:
            logger.info(
                "%s [LLM] Discarding interrupted partial response",
                session.log_prefix(),
            )

            # Remove the user message because no valid assistant turn
            # was completed.
            if history and history[-1] is user_message:
                history.pop()

            raise LLMError(
                "LLM response interrupted by barge-in"
            )
        
        # Handle empty responses by removing the user message and raising an error.
        if not full_response.strip():
            if history and history[-1] is user_message:
                history.pop()

            logger.error(
                "%s [LLM ERROR] Empty response received",
                session.log_prefix(),
            )

            raise LLMError(
                "LLM returned an empty response"
            )

        parsed = self._parse_structured(full_response, session)

        if parsed is None:
            logger.warning(
                "%s [LLM] No structured intent in response. "
                "Raw response starts with: %r",
                session.log_prefix(),
                full_response[:300],
            )

            # 1) Ask the model once to reformat its own reply as JSON.
            if (getattr(session.settings, "llm_json_retry", True)
            and not (speech is not None and speech.pushed)):
                parsed = await self._retry_for_json(
                    messages, full_response, session
                )

                if session.cancel_event.is_set():
                    if history and history[-1] is user_message:
                        history.pop()

                    raise LLMError(
                        "LLM response interrupted by barge-in"
                    )

            # 2) Last resort: plain text reply, intent guessed from keywords.
            if parsed is None:
                parsed = self._fallback_response(
                    full_response, user_text, session
                )
        
        if speech is not None and not speech.pushed and parsed.response:   # NEW
            speech.push_text(parsed.response)

        # Append the assistant's response to the session conversation history 
        # Store the assistant turn in the same JSON shape the system prompt
        # demands. If history holds plain-text assistant turns, the model
        # imitates them and stops returning {"intent", "response"} JSON,
        # which breaks intent detection on every provider.
        history.append(
            {
                "role": "assistant",
                "content": parsed.model_dump_json(),
            }
        )

        self._trim_history(history)

        logger.info(
            "%s [LLM] Response ready: intent=%s chars=%d",
            session.log_prefix(),
            parsed.intent,
            len(parsed.response),
        )

        return parsed