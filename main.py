import os
import secrets
import time
from pathlib import Path
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, UploadFile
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
    username = data.username.strip().lower()
    account = ACCOUNTS.get(username)
    admin = username in ("admin-garden", "admin-cedar")
    if admin:
        building = username.removeprefix("admin-")
        password = os.getenv(f"ADMIN_{building.upper()}_PASSWORD")
        if password:
            account = (password, "מנהל", building)
    if not account or not secrets.compare_digest(data.password.encode(), account[0].encode()):
        raise HTTPException(401)
    _, name, building = account
    token = secrets.token_urlsafe(32)
    now = time.monotonic()
    with lock:
        for key in list(sessions):
            if sessions[key][1] <= now:
                del sessions[key]
        sessions[token] = building, now + 3600, admin
    return dict(token=token, name=name, address=rag.ADDRESSES[building],
                admin=admin, embeddings=bool(os.getenv("OPENAI_API_KEY")))


def resident(auth: HTTPAuthorizationCredentials | None = Depends(bearer)):
    token = auth.credentials if auth else ""
    with lock:
        building, expiry, admin = sessions.get(token, (None, 0, False))
        if expiry <= time.monotonic():
            sessions.pop(token, None)
            raise HTTPException(401)
    return token, building, admin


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


@app.post("/api/documents/upload")
def upload(file: UploadFile, session=Depends(resident)):
    if not session[2]:
        raise HTTPException(403, "רק מנהל הבניין יכול להעלות מסמכים")
    data = file.file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "גודל הקובץ מוגבל ל־5 MB")
    try:
        return rag.upload(session[1], file.filename or "", data)
    except rag.InvalidDocument as exc:
        raise HTTPException(400, str(exc)) from None
    except FileExistsError:
        raise HTTPException(409, "כבר קיים מסמך בשם הזה בבניין") from None
    except Exception:
        raise HTTPException(503, "המסמך לא נשמר. בדקו את הגדרות השרת ומפתח OpenAI") from None


@app.get("/api/health")
def health():
    return {"status": "ok"}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "client/house-committee/dist/house-committee/browser", html=True, check_dir=False))
