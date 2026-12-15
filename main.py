import os
import secrets
import time
from pathlib import Path
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

import rag

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
# Fictional classroom accounts only. No user-supplied building identifier.
ACCOUNTS = {"noam": ("Garden12", "נועם", "garden"), "tal": ("Cedar8", "טל", "cedar")}
sessions = {}
lock = Lock()
bearer = HTTPBearer(auto_error=False)


class Credentials(BaseModel):
    username: str = Field(max_length=50)
    password: str = Field(max_length=128)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=600)


@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/login")
def login(data: Credentials):
    account = ACCOUNTS.get(data.username.strip().lower())
    if not account or not secrets.compare_digest(data.password.encode(), account[0].encode()):
        raise HTTPException(401)
    _, name, building = account
    token = secrets.token_urlsafe(32)
    now = time.monotonic()
    with lock:
        for key in list(sessions):
            if sessions[key][1] <= now:
                del sessions[key]
        sessions[token] = building, now + 3600
    return dict(token=token, name=name, address=rag.ADDRESSES[building])


def resident(auth: HTTPAuthorizationCredentials | None = Depends(bearer)):
    token = auth.credentials if auth else ""
    with lock:
        building, expiry = sessions.get(token, (None, 0))
        if expiry <= time.monotonic():
            sessions.pop(token, None)
            raise HTTPException(401)
    return token, building


@app.post("/api/logout")
def logout(session=Depends(resident)):
    with lock:
        sessions.pop(session[0], None)
    return {"ok": True}


@app.post("/api/chat")
def chat(data: Question, session=Depends(resident)):
    try:
        return rag.ask_question(session[1], data.question)
    except Exception:
        raise HTTPException(503, "Answer unavailable") from None


@app.get("/api/health")
def health():
    return {"status": "ok"}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "client/house-committee/dist/house-committee/browser", html=True, check_dir=False))
