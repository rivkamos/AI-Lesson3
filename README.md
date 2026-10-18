# Building Committee AI

A student demo of a RAG (Retrieval-Augmented Generation) system for a building committee.
Upload documents (PDF, TXT, DOCX) and ask the AI questions about them.

- **Backend:** Python, FastAPI, LlamaIndex, ChromaDB, OpenAI (`gpt-4o-mini` + `text-embedding-3-small`)
- **Frontend:** Angular 21 (`client/house-committee`)

## Quick start (Windows PowerShell)

Backend (from this folder):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install fastapi uvicorn python-multipart
pip install chromadb pypdf python-docx
pip install llama-index-core llama-index-llms-openai llama-index-embeddings-openai llama-index-vector-stores-chroma
$env:OPENAI_API_KEY = "your_key"
uvicorn main:app --reload
```

Frontend (second window):

```powershell
cd client\house-committee
npm install
npm start
```

Open http://localhost:4200 (API docs: http://localhost:8000/docs).

Never commit your API key. Uploaded files (`uploads/`) and the Chroma database (`chroma/`) are local only and ignored by Git.

## Full instructions

See [RUN_GUIDE.md](RUN_GUIDE.md) for the detailed setup, usage and troubleshooting guide.
