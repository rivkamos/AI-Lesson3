# Run Guide – Building Committee AI

Step-by-step instructions for running the project on **Windows PowerShell**.

## 1. Project overview

A small RAG (Retrieval-Augmented Generation) system for a building committee.
You upload documents (PDF, TXT, DOCX) and then ask questions about them in a chat.

| Part | Technology |
|------|------------|
| Backend | Python, FastAPI, Uvicorn |
| RAG pipeline | LlamaIndex, ChromaDB (vector database) |
| AI models | OpenAI `gpt-4o-mini` (answers) and `text-embedding-3-small` (embeddings) |
| Frontend | Angular 21 (in `client\house-committee`) |

How it works: uploaded file → text extracted → split into chunks → OpenAI embeddings → saved in Chroma.
When you ask a question, the most relevant chunks are found and sent to OpenAI to write the answer.

## 2. Prerequisites

- **Python 3.10+** – check with `python --version`
- **Node.js** (LTS) and **npm** – check with `node --version` and `npm --version`
- An **OpenAI API key** (from https://platform.openai.com/api-keys)

## 3. Backend setup

Run all backend commands from the `RAG` folder (the folder that contains `main.py`):

```powershell
cd "<path-to-project>\RAG"
```

Create and activate a virtual environment, then install the dependencies
(these are the same commands listed in `req-new.txt`):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

pip install fastapi uvicorn python-multipart
pip install chromadb pypdf python-docx
pip install llama-index-core llama-index-llms-openai llama-index-embeddings-openai llama-index-vector-stores-chroma
```

If PowerShell blocks the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 4. Set `OPENAI_API_KEY` securely

The backend reads the key **only** from the `OPENAI_API_KEY` environment variable.
Never write the key in code, in Angular, or in a file you commit to Git.

For the current PowerShell window only (simplest, recommended for students):

```powershell
$env:OPENAI_API_KEY = "sk-your-key-here"
```

You must do this in every new PowerShell window before starting the backend.

To save it for your Windows user (new windows will have it):

```powershell
setx OPENAI_API_KEY "sk-your-key-here"
```

After `setx`, close and reopen PowerShell.

Rules: don't share the key, don't paste it in chat or screenshots, and don't commit it.
`.env` files are already ignored by Git.

## 5. Start the backend

In the `RAG` folder, with the virtual environment active and the key set:

```powershell
uvicorn main:app --reload
```

The backend runs on port 8000. On the first start, if the database is empty, it indexes the files already in `uploads\` (this needs the API key).

## 6. Start the Angular frontend

Open a **second** PowerShell window:

```powershell
cd "<path-to-project>\RAG\client\house-committee"
npm install
npm start
```

`npm start` runs `ng serve`. Keep both windows open.

## 7. Local URLs

| What | URL |
|------|-----|
| Frontend (Angular) | http://localhost:4200 |
| Backend (status) | http://localhost:8000 |
| Health check | http://localhost:8000/api/health |
| API documentation (Swagger) | http://localhost:8000/docs |

The frontend calls the backend at `http://localhost:8000`, so the backend must run on port 8000.

## 8. Upload documents

1. Open http://localhost:4200.
2. Click the documents link in the sidebar (route `/documents`).
3. Choose a PDF, TXT or DOCX file and upload it.
4. Wait for the progress bar and the success message. The file appears in the uploaded list.

Uploading a file with the same name replaces the old version.

## 9. Ask questions

1. In the sidebar, open the AI chat page (route `/ai-chat`).
2. Type a question about your uploaded documents and send it.
3. The answer is shown together with the source files it came from.

If the answer is not in the documents, the assistant says so instead of guessing.

## 10. Where data is stored

Both folders are inside `RAG\` and are **not** committed to Git:

| Data | Location |
|------|----------|
| Uploaded files | `RAG\uploads\` |
| Chroma embeddings | `RAG\chroma\` (collection `building_docs_openai`) |

To start from scratch, stop the backend and delete the `RAG\chroma` folder.
The files in `uploads\` are indexed again on the next start.

## 11. Troubleshooting

**Missing API key** – errors mentioning `OPENAI_API_KEY` or "No API key found":
set it in the same PowerShell window where you start `uvicorn` (section 4). Check with `echo $env:OPENAI_API_KEY`.
Note: if the key was missing at the first start, the existing files in `uploads\` were not indexed; upload them again from the Angular page.

**`uvicorn` is not recognized / `ModuleNotFoundError`** – activate the virtual environment
(`.\venv\Scripts\Activate.ps1`) and run the `pip install` commands again. Make sure you run `uvicorn` from the `RAG` folder.

**`npm` errors or `ng` not found** – run `npm install` inside `client\house-committee` first, then `npm start`.

**Port already in use** – close the other program or old terminal using port 8000 or 4200.

**OpenAI connection errors (401, 429, timeout)** –
401 means the key is wrong; 429 means no credit/quota or too many requests (check billing on the OpenAI platform);
a timeout means checking your internet connection or proxy/firewall.

**Frontend shows a network error** – check that the backend is running and http://localhost:8000/api/health returns `{"status":"ok", ...}`.
