import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.routers import chat

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(title="Children of Adam RAG Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later in prod
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)

# ----------------------------
# Static frontend
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui():
    """
    Serve the chat UI on root instead of JSON.
    """
    index_file = STATIC_DIR / "index.html"
    return FileResponse(str(index_file))


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """
    Optional: stops favicon 404 noise.
    If you don't have favicon.ico, safely return 204.
    """
    fav = STATIC_DIR / "favicon.ico"
    if fav.exists():
        return FileResponse(str(fav))
    return ("", 204)


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}