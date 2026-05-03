from contextlib import asynccontextmanager
import os

from fastapi import FastAPI

from app.api import routes_sessions, routes_chat, routes_traces
from app.api.errors import HelixError, helix_error_handler
from app.db.session import init_db
from app.obs.logging import configure_logging
from app.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    # google-genai reads GOOGLE_API_KEY from os.environ; pydantic-settings
    # only populates the settings object. Bridge the two so ADK works.
    if settings.google_api_key:
        os.environ.setdefault("GOOGLE_API_KEY", settings.google_api_key)
    await init_db()
    yield


app = FastAPI(title="Helix SROP", version="0.1.0", lifespan=lifespan)

app.include_router(routes_sessions.router, prefix="/v1")
app.include_router(routes_chat.router, prefix="/v1")
app.include_router(routes_traces.router, prefix="/v1")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


# Map any HelixError subclass to its RFC 7807 response.
app.add_exception_handler(HelixError, helix_error_handler)