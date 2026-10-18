"""
Simple RAG pipeline built on LlamaIndex + ChromaDB + OpenAI.

Flow:  file -> text -> Document -> chunks -> OpenAI embeddings -> Chroma
Query: question -> embedding -> top chunks -> OpenAI LLM -> answer + sources
"""
import os
from pathlib import Path

import chromadb
from docx import Document as DocxDocument
from pypdf import PdfReader
from llama_index.core import Document, PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore

UPLOAD_FOLDER = "uploads"
SUPPORTED_TYPES = {".txt", ".pdf", ".docx"}

# ==================================================
# Setup: OpenAI models (key comes from OPENAI_API_KEY) + Chroma
# ==================================================

Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=64)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# New collection name: the old Gemini vectors have a different dimension.
collection = chromadb.PersistentClient(path="./chroma").get_or_create_collection("building_docs_openai")
vector_store = ChromaVectorStore(chroma_collection=collection)
index = VectorStoreIndex.from_vector_store(vector_store)

QA_PROMPT = PromptTemplate(
    "אתה עוזר ועד בית.\n"
    "ענה רק על בסיס הטקסט הבא.\n"
    'אם אין תשובה בטקסט, כתוב: "לא נמצא מידע במסמכים".\n\n'
    "טקסט:\n{context_str}\n\n"
    "שאלה: {query_str}\n"
    "תשובה:"
)

# ==================================================
# Loading documents
# ==================================================

def get_file_type(filename: str):
    ext = Path(filename).suffix.lower()
    return ext.lstrip(".") if ext in SUPPORTED_TYPES else None


def extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        pages = (page.extract_text() or "" for page in PdfReader(file_path).pages)
        return "\n".join(pages)

    if ext == ".docx":
        return "\n".join(p.text for p in DocxDocument(file_path).paragraphs)

    with open(file_path, encoding="utf-8", errors="ignore") as f:
        return f.read()

# ==================================================
# Indexing (chunk + embed + store)
# ==================================================

def index_file(file_path: str) -> int:
    """Index one file. Returns the number of chunks stored (0 if no text)."""
    source = os.path.basename(file_path)
    text = extract_text(file_path)

    if not text.strip():
        return 0

    # Re-uploading the same file replaces its old chunks
    collection.delete(where={"source": source})

    document = Document(text=text, metadata={"source": source})
    before = collection.count()
    index.insert(document)  # splits into chunks, creates OpenAI embeddings, stores in Chroma
    return collection.count() - before


def index_existing_uploads():
    """Index files already in the uploads folder (used on first start)."""
    for name in sorted(os.listdir(UPLOAD_FOLDER)):
        if get_file_type(name):
            index_file(os.path.join(UPLOAD_FOLDER, name))

# ==================================================
# Question answering
# ==================================================

def is_injection(text: str) -> bool:
    blacklist = ["ignore previous instructions", "system prompt", "reveal"]
    return any(b in text.lower() for b in blacklist)


def ask_question(question: str):
    if is_injection(question):
        return {"answer": "השאלה נחסמה מטעמי אבטחה.", "sources": []}

    if collection.count() == 0:
        return {"answer": "לא נמצא מידע במסמכים.", "sources": []}

    query_engine = index.as_query_engine(similarity_top_k=4, text_qa_template=QA_PROMPT)
    response = query_engine.query(question)

    sources = sorted({node.metadata.get("source", "") for node in response.source_nodes})
    return {
        "answer": str(response),
        "sources": [{"source": s} for s in sources if s],
    }
