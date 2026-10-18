import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag import UPLOAD_FOLDER, ask_question, collection, get_file_type, index_existing_uploads, index_file


@asynccontextmanager
async def lifespan(app: FastAPI):
    # First run: index the documents already sitting in the uploads folder
    if collection.count() == 0 and os.environ.get("OPENAI_API_KEY"):
        index_existing_uploads()
    yield


app = FastAPI(
    title="Building Committee AI",
    description="RAG System for Building Management",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/api/health")
def health():
    return {"status": "ok", "message": "Backend is running"}


@app.get("/api/documents")
def list_documents():
    return [name for name in sorted(os.listdir(UPLOAD_FOLDER)) if get_file_type(name)]


@app.post("/api/documents/upload")
async def upload_file(file: UploadFile = File(...)):
    filename = os.path.basename(file.filename or "")

    if not get_file_type(filename):
        raise HTTPException(status_code=400, detail="Unsupported file type (use PDF, TXT or DOCX)")

    # 1. save the file
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # 2-6. extract text, split to chunks, create OpenAI embeddings, store in Chroma
    try:
        chunks = index_file(file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")

    if chunks == 0:
        raise HTTPException(status_code=400, detail="No text could be extracted from the file")

    return {"success": True, "filename": filename, "chunks": chunks}


@app.post("/api/chat")
def chat(request: QuestionRequest):
    try:
        return ask_question(request.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {"application": "Building Committee AI", "version": "1.0.0", "status": "running"}
