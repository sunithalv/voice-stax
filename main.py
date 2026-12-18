import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi.responses import FileResponse

from voicestax import create_voice_app, VoiceSettings

load_dotenv()


settings = VoiceSettings(
    app_name="VoiceStax",
    first_speaker="assistant",
    initial_message=(
        f"Hello! I am VoiceStax your AI Assistant. "
        "How can I help?"
    ),
)


# Optional access control. Without DEMO_TOKEN anyone can connect, as before. With
# DEMO_TOKEN=secret in .env, only clients that connect with ?token=secret are
# accepted: open http://localhost:8000/?token=secret
DEMO_TOKEN = os.getenv("DEMO_TOKEN")


def authenticate(websocket):
    """Called for every new connection, before it is accepted.

    Return True or a dict of caller details to accept, False to refuse.
    """
    if not DEMO_TOKEN:
        return True
    if websocket.query_params.get("token") == DEMO_TOKEN:
        return {"user_id": "demo"}
    return False


def create_app():
    app = create_voice_app(settings=settings, authenticate=authenticate)

    base_dir = Path(__file__).parent
    html_path = base_dir / "examples" / "html" / "chatbot.html"

    @app.get("/")
    async def serve_html():
        return FileResponse(html_path)

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
    )