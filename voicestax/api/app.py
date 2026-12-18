"""
FastAPI application factory for the VoiceStax voice agent API.

This module creates and configures a FastAPI application instance for
the VoiceStax voice agent API. It resolves VoiceStax settings, registers
the WebSocket routes, and returns the configured application.

The module provides:
- create_voice_app(): Factory function that creates a configured
  FastAPI application for deployment with an ASGI server such as Uvicorn.
"""
from fastapi import FastAPI
from typing import Optional

from voicestax.config.settings import VoiceSettings, get_settings
from voicestax._version import __version__
from voicestax.utils.logger import setup_logging, logging_is_configured, logger


def create_voice_app(
    settings: Optional[VoiceSettings] = None,
    custom_llm_provider=None,
    authenticate=None,
) -> FastAPI:
    """
    Create a configured FastAPI application for VoiceStax.

    If settings are provided, they override the defaults.
    Otherwise, settings are loaded from environment variables/.env.

    authenticate: optional function (normal or async) that decides who may
    connect. It receives the WebSocket before it is accepted and returns True or
    a dict of caller details (kept on the session as `session.caller`) to accept,
    or False or None to refuse. If it raises or takes longer than 5 s the
    connection is refused. Without it, any client can connect.
    """

    resolved_settings = get_settings(override=settings)
    
    # Configure logging only if nobody else has: a host application's handlers
    # (or its own setup_logging call) are left alone.
    if not logging_is_configured():
        setup_logging(level=resolved_settings.log_level)
    elif "log_level" in resolved_settings.model_fields_set:
        logger.setLevel(resolved_settings.log_level.upper())

    logger.info("Creating VoiceStax FastAPI application")

    app = FastAPI(
        title="VoiceStax Voice Agent",
        version=__version__,
        description=(
            "Real-time voice agent framework with pluggable "
            "STT, LLM, and TTS providers."
        ),
    )

    from voicestax.api.websocket_routes import create_router

    app.include_router(
        create_router(
            resolved_settings,
            custom_llm_provider=custom_llm_provider,
            authenticate=authenticate,
        )
    )

    logger.info("WebSocket router registered")

    return app