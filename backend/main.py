"""FastAPI application entry point for the Medical AI Assistant."""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from starlette.requests import Request
from starlette.responses import Response

from backend.config import GEMINI_API_KEY
from backend.models.chat_message import ChatMessage  # noqa: F401
from backend.models.interaction import Interaction  # noqa: F401
from backend.models.memory import MedicalMemory  # noqa: F401
from backend.models.profile_insight import ProfileInsight  # noqa: F401
from backend.models.user import User  # noqa: F401
from backend.routes.chat import router as chat_router
from backend.routes.profile import router as profile_router
from backend.services.db import Base, engine

logger = logging.getLogger("backend.main")

MAX_DB_RETRIES = 10
DB_RETRY_DELAY = 2


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate configuration and create database tables on startup."""
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. "
            "Set it in backend/.env or as an environment variable. "
            "See .env.example for details."
        )
    for attempt in range(1, MAX_DB_RETRIES + 1):
        try:
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            logger.info("Database tables created (attempt %d).", attempt)
            break
        except Exception as exc:
            logger.warning("DB connection attempt %d failed: %s", attempt, exc)
            if attempt == MAX_DB_RETRIES:
                raise
            await asyncio.sleep(DB_RETRY_DELAY)
    yield


app = FastAPI(title="Medical AI Assistant", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    """Attach a unique X-Request-ID header to every request and response."""
    request_id = str(uuid.uuid4())
    logger.info("%s %s request_id=%s", request.method, request.url.path, request_id)
    response: Response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
async def health():
    """Check application health including database connectivity."""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "database": "unavailable"},
        )


app.include_router(chat_router)
app.include_router(profile_router)
