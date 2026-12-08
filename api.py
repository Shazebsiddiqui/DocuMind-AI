from __future__ import annotations

import os
import re
import shutil
import threading
import uuid
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core._api import LangChainBetaWarning
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

load_dotenv()
warnings.filterwarnings("ignore", category=LangChainBetaWarning)

from src.bm25_retriever import instantiate_bm25retriever
from src.chatbot_response import ChatbotResponse
from src.conversation_history import ConversationSummaryMemory
from src.decide_query_complexity import QueryComplexity
from src.model_configs import embedF, llm
from src.multi_hop_retriever import MultiHopRetriever
from src.multi_query_retriever import MultiQueryRetriever
from src.preprocess_documents import SUPPORTED_EXTENSIONS, load_chunk_store
from src.semantic_retriever import SemanticRetriever

BASE_DIR = Path(__file__).resolve().parent
INPUT_DATA_PATH = BASE_DIR / "data" / "raw"
OUTPUT_DATA_PATH = BASE_DIR / "data" / "vectors"
PROMPT_PATH = BASE_DIR / "prompts" / "mainRAG-prompt.md"
STATIC_DIR = BASE_DIR / "static"

SOURCE_GROUNDING_NOTE = (
    "Responses are synthesized from your indexed knowledge base. "
    "Always verify critical details against the original source documents."
)

LANGUAGE_INSTRUCTIONS: Dict[str, str] = {
    "en": (
        "\n\n## Language & Formatting Preference\n"
        "- Respond in clear, well-structured English.\n"
        "- Adapt your explanation style to the document's domain (academic, technical, business, medical, scientific, or legal).\n"
        "- Use clean Markdown (bold key concepts, bullet points, or short callouts) and cite relevant document names, headings, or section numbers when present."
    ),
    "hi": (
        "\n\n## Language & Formatting Preference\n"
        "- Respond in clear, natural Hindi (Devanagari script) so the user can understand easily.\n"
        "- Preserve important technical terms, headings, or section/figure numbers from the source document alongside the Hindi explanation.\n"
        "- Ground your answer strictly in the provided context and format with clean Markdown."
    ),
    "hinglish": (
        "\n\n## Language & Formatting Preference\n"
        "- Respond in natural Hinglish (conversational Hindi written in Roman/Latin script mixed with clear English domain terms from the documents).\n"
        "- Ground your answer strictly in the provided context, cite relevant source sections/headings when available, and format with clean Markdown."
    ),
}

GREETING_WORDS = {
    "hi",
    "hello",
    "hey",
    "namaste",
    "namaskar",
    "good morning",
    "good afternoon",
    "good evening",
    "hii",
    "helo",
}

GREETING_RESPONSES = {
    "en": (
        "Hello! I am **DocuMind AI**, your universal document research & knowledge assistant. "
        "Upload PDFs, TXT, Markdown, or Word (`.docx`) files — from research papers and technical manuals "
        "to business reports, notes, or contracts — and ask me anything with full source citations."
    ),
    "hi": (
        "नमस्ते! मैं **DocuMind AI** हूँ, आपका यूनिवर्सल डॉक्यूमेंट रिसर्च और नॉलेज असिस्टेंट। "
        "आप कोई भी `.pdf`, `.txt`, `.md` या `.docx` दस्तावेज़ (रिसर्च पेपर, टेक्निकल मैनुअल, नोट्स, बिज़नेस रिपोर्ट या कॉन्ट्रैक्ट) अपलोड करके "
        "स्रोत और सेक्शन रेफरेंस के साथ सटीक उत्तर प्राप्त कर सकते हैं।"
    ),
    "hinglish": (
        "Namaste! Main **DocuMind AI** hoon, aapka universal document research & knowledge assistant. "
        "Aap koi bhi `.pdf`, `.txt`, `.md` ya `.docx` file upload karke — chahe notes hon, technical docs, research papers ya business reports — "
        "sawaal pooch sakte hain aur main verified source citations ke saath jawab dunga."
    ),
}


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    history: Optional[List[HistoryMessage]] = None
    language: Literal["en", "hi", "hinglish"] = "en"


class CitationItem(BaseModel):
    id: int
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    snippet: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    complexity_tier: str
    citations: List[CitationItem]
    subqueries: List[str]
    disclaimer: str
    language: str


class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    modified_at: str
    indexed: bool


class DocumentsResponse(BaseModel):
    documents: List[DocumentInfo]
    total_documents: int
    total_chunks: int


class UploadResponse(BaseModel):
    status: str
    filename: str
    file_type: str
    size_bytes: int
    total_documents: int
    total_chunks: int
    message: str


class DeleteDocumentResponse(BaseModel):
    status: str
    filename: str
    total_documents: int
    total_chunks: int
    message: str


class RagPipelineManager:
    """Thread-safe wrapper around the existing src/ Hybrid RAG pipeline."""

    def __init__(self) -> None:
        self._index_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self.sessions: Dict[str, ConversationSummaryMemory] = {}
        self.preprocessed_docs: List[Any] = []
        self.sparse_retriever = None
        self.dense_retriever = None
        self.complexity_decider = QueryComplexity(model=llm)

        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            self.base_rag_prompt = f.read()

        self.response_generators: Dict[str, ChatbotResponse] = {
            lang: ChatbotResponse(
                model=llm,
                rag_prompt_template=(
                    self.base_rag_prompt.replace("## Inputs", f"{suffix.strip()}\n\n## Inputs", 1)
                    if "## Inputs" in self.base_rag_prompt
                    else self.base_rag_prompt + suffix
                ),
            )
            for lang, suffix in LANGUAGE_INSTRUCTIONS.items()
        }

    def initialize_or_refresh_index(self, force_rebuild: bool = False) -> int:
        """Load supported documents from data/raw and initialize BM25 + FAISS retrievers."""
        with self._index_lock:
            INPUT_DATA_PATH.mkdir(parents=True, exist_ok=True)
            supported_files = sorted(
                f
                for f in INPUT_DATA_PATH.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            )

            if not supported_files:
                if OUTPUT_DATA_PATH.exists():
                    shutil.rmtree(OUTPUT_DATA_PATH)
                self.preprocessed_docs = []
                self.sparse_retriever = None
                self.dense_retriever = None
                return 0

            if force_rebuild and OUTPUT_DATA_PATH.exists():
                shutil.rmtree(OUTPUT_DATA_PATH)

            self.preprocessed_docs = load_chunk_store(data_path=str(INPUT_DATA_PATH))
            self.sparse_retriever = instantiate_bm25retriever(documents=self.preprocessed_docs)
            self.dense_retriever = SemanticRetriever(
                embedding_function=embedF,
                prepped_docs=self.preprocessed_docs,
                vectordb_output_path=str(OUTPUT_DATA_PATH),
            ).retriever
            return len(self.preprocessed_docs)

    def get_or_create_memory(
        self,
        session_id: Optional[str],
        history: Optional[List[HistoryMessage]] = None,
    ) -> tuple[str, ConversationSummaryMemory]:
        sid = session_id.strip() if session_id and session_id.strip() else str(uuid.uuid4())
        with self._session_lock:
            if sid in self.sessions:
                return sid, self.sessions[sid]

            memory = ConversationSummaryMemory(model=llm, k=3)
            if history:
                recent = history[-memory.window :]
                for item in recent:
                    if item.role == "user":
                        memory.conversations.append(HumanMessage(content=item.content))
                    else:
                        memory.conversations.append(AIMessage(content=item.content))
            else:
                memory.append(
                    AIMessage(
                        content="Welcome to DocuMind AI. Upload documents or ask any question about your knowledge base."
                    )
                )

            self.sessions[sid] = memory
            return sid, memory

    @staticmethod
    def _extract_section_hint(text: str) -> Optional[str]:
        """Extract a likely heading, chapter, or section label from a retrieved document chunk."""
        patterns = [
            r"(?im)^\s*#{1,4}\s+([^\n]{3,80})",
            r"(?im)^\s*(CHAPTER\s+[IVXLC0-9]+[^\n]{0,60})",
            r"(?im)^\s*(?:Section|Sec\.?|Article)\s+(\d+[A-Z]?(?:\(\d+\))?[^\n.]{0,60})",
            r"(?im)^\s*(\d+(?:\.\d+)*[A-Z]?\.\s+[A-Z][^\n.—–-]{3,65})",
            r"(?i)\b((?:Section|Article)\s+\d+[A-Z]?(?:\s*\([a-z0-9]+\))*)",
        ]
        for idx, pattern in enumerate(patterns):
            match = re.search(pattern, text)
            if match:
                label = re.sub(
                    r"\s+",
                    " ",
                    match.group(1) if match.lastindex else match.group(0),
                ).strip()
                if idx == 2:
                    label = f"Section {label}"
                return label[:80]
        return None

    @classmethod
    def _format_citations(cls, docs: List[Any]) -> List[CitationItem]:
        citations: List[CitationItem] = []
        seen = set()

        for doc in docs:
            metadata = getattr(doc, "metadata", {}) or {}
            raw_source = metadata.get("source", "Unknown Document")
            source_name = os.path.basename(str(raw_source))

            page_num: Optional[int] = None
            page_label = metadata.get("page_label")
            if page_label is not None and str(page_label).isdigit():
                page_num = int(str(page_label))
            elif isinstance(metadata.get("page"), int):
                page_num = metadata["page"] + 1

            content = (getattr(doc, "page_content", "") or "").strip()
            dedup_key = (source_name, page_num, content[:120])
            if dedup_key in seen or not content:
                continue
            seen.add(dedup_key)

            cleaned_snippet = re.sub(r"\n{3,}", "\n\n", content)
            citations.append(
                CitationItem(
                    id=len(citations) + 1,
                    source=source_name,
                    page=page_num,
                    section=cls._extract_section_hint(content),
                    snippet=cleaned_snippet[:900],
                )
            )

        return citations

    def answer_query(self, req: ChatRequest) -> ChatResponse:
        query = req.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="Query cannot be empty.")

        sid, memory = self.get_or_create_memory(req.session_id, req.history)

        if self.sparse_retriever is None or self.dense_retriever is None:
            return ChatResponse(
                session_id=sid,
                answer=(
                    "Your knowledge base is currently empty. "
                    "Upload a `.pdf`, `.txt`, `.md`, or `.docx` document in the sidebar to start asking questions."
                ),
                complexity_tier="no_documents",
                citations=[],
                subqueries=[],
                disclaimer=SOURCE_GROUNDING_NOTE,
                language=req.language,
            )

        normalized_lower = re.sub(r"[!.,?]+", "", query.lower()).strip()
        if normalized_lower in GREETING_WORDS:
            greeting_reply = GREETING_RESPONSES[req.language]
            with self._session_lock:
                memory.append(HumanMessage(content=query))
                memory.append(AIMessage(content=greeting_reply))
            return ChatResponse(
                session_id=sid,
                answer=greeting_reply,
                complexity_tier="simple_conversation",
                citations=[],
                subqueries=[],
                disclaimer=SOURCE_GROUNDING_NOTE,
                language=req.language,
            )

        try:
            complexity_tier = self.complexity_decider.invoke(
                user_query=query,
                memory=memory,
            )
        except Exception:
            complexity_tier = "complex"

        retrieved_docs: List[Any] = []
        subquery_plus_docs = ""
        subqueries: List[str] = []

        with self._index_lock:
            sparse = self.sparse_retriever
            dense = self.dense_retriever
            indexed_filenames = sorted(
                {
                    os.path.basename(str((getattr(doc, "metadata", {}) or {}).get("source", "")))
                    for doc in self.preprocessed_docs
                    if (getattr(doc, "metadata", {}) or {}).get("source")
                }
            )

        if complexity_tier == "complex":
            multiquery_retriever = MultiQueryRetriever(
                model=llm,
                bm25_retriever=sparse,
                semantic_retriever=dense,
            )
            retrieved_docs.extend(
                multiquery_retriever.invoke(user_query=query, memory=memory)
            )
            subqueries = list(multiquery_retriever.sub_queries)

        elif complexity_tier in ("multi_hop", "multi-hop"):
            multihop_retriever = MultiHopRetriever(
                model=llm,
                bm25_retriever=sparse,
                semantic_retriever=dense,
            )
            subquery_plus_docs += multihop_retriever.invoke(
                user_query=query,
                memory=memory,
            )
            subqueries = list(multihop_retriever.subqueries)
            for doc_group in multihop_retriever.retrieved_respective_documents:
                retrieved_docs.extend(doc_group)

        else:
            # Handle simple_conversation naturally without rejecting any domain
            subquery_plus_docs = (
                "Currently indexed documents in knowledge base: "
                + (", ".join(indexed_filenames) if indexed_filenames else "None")
                + "\nRespond helpfully and conversationally to the user's latest message."
            )

        with self._session_lock:
            memory.append(HumanMessage(content=query))

        generator = self.response_generators.get(req.language, self.response_generators["en"])
        docs_for_prompt = retrieved_docs if complexity_tier == "complex" else []
        ai_resp = generator.invoke(
            memory=memory,
            subquery_docs=subquery_plus_docs,
            documents=docs_for_prompt,
        )

        with self._session_lock:
            memory.append(AIMessage(content=ai_resp))

        citations = self._format_citations(retrieved_docs)
        return ChatResponse(
            session_id=sid,
            answer=ai_resp,
            complexity_tier=str(complexity_tier),
            citations=citations,
            subqueries=subqueries,
            disclaimer=SOURCE_GROUNDING_NOTE,
            language=req.language,
        )


rag_manager: Optional[RagPipelineManager] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global rag_manager
    rag_manager = RagPipelineManager()
    await run_in_threadpool(rag_manager.initialize_or_refresh_index, False)
    yield


app = FastAPI(
    title="DocuMind AI — Universal Knowledge Workspace API",
    description="FastAPI wrapper for the hybrid BM25 + FAISS multi-query/multi-hop Document AI Assistant.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_manager() -> RagPipelineManager:
    if rag_manager is None:
        raise HTTPException(status_code=503, detail="RAG pipeline is still initializing.")
    return rag_manager


def _list_documents() -> List[DocumentInfo]:
    INPUT_DATA_PATH.mkdir(parents=True, exist_ok=True)
    manager = _get_manager()
    indexed_sources = {
        os.path.basename(str((getattr(doc, "metadata", {}) or {}).get("source", "")))
        for doc in manager.preprocessed_docs
    }

    items: List[DocumentInfo] = []
    for path in sorted(INPUT_DATA_PATH.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            stat = path.stat()
            items.append(
                DocumentInfo(
                    filename=path.name,
                    file_type=path.suffix.lower().lstrip("."),
                    size_bytes=stat.st_size,
                    modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                    indexed=path.name in indexed_sources,
                )
            )
    return items


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    manager = _get_manager()
    docs = _list_documents()
    return {
        "status": "ok",
        "documents_count": len(docs),
        "chunks_count": len(manager.preprocessed_docs),
        "supported_formats": list(SUPPORTED_EXTENSIONS),
        "cohere_configured": bool(os.getenv("COHERE_API_KEY")),
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    manager = _get_manager()
    return await run_in_threadpool(manager.answer_query, payload)


@app.get("/api/documents", response_model=DocumentsResponse)
async def documents_endpoint() -> DocumentsResponse:
    manager = _get_manager()
    docs = _list_documents()
    return DocumentsResponse(
        documents=docs,
        total_documents=len(docs),
        total_chunks=len(manager.preprocessed_docs),
    )


@app.post("/api/upload", response_model=UploadResponse)
async def upload_endpoint(file: UploadFile = File(...)) -> UploadResponse:
    manager = _get_manager()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    safe_name = os.path.basename(file.filename).strip()
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed formats: {', '.join(SUPPORTED_EXTENSIONS)}.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    INPUT_DATA_PATH.mkdir(parents=True, exist_ok=True)
    target_path = INPUT_DATA_PATH / safe_name
    with open(target_path, "wb") as out_file:
        out_file.write(content)

    total_chunks = await run_in_threadpool(manager.initialize_or_refresh_index, True)
    docs = _list_documents()

    return UploadResponse(
        status="success",
        filename=safe_name,
        file_type=ext.lstrip("."),
        size_bytes=len(content),
        total_documents=len(docs),
        total_chunks=total_chunks,
        message=f"Uploaded '{safe_name}' and refreshed vector index ({total_chunks} chunks across {len(docs)} documents).",
    )


@app.delete("/api/documents/{filename}", response_model=DeleteDocumentResponse)
async def delete_document_endpoint(filename: str) -> DeleteDocumentResponse:
    manager = _get_manager()
    safe_name = os.path.basename(filename).strip()
    if not safe_name or safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    target_path = (INPUT_DATA_PATH / safe_name).resolve()
    raw_root = INPUT_DATA_PATH.resolve()
    if target_path.parent != raw_root or not target_path.is_file():
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found.")

    target_path.unlink()
    total_chunks = await run_in_threadpool(manager.initialize_or_refresh_index, True)
    docs = _list_documents()

    return DeleteDocumentResponse(
        status="deleted",
        filename=safe_name,
        total_documents=len(docs),
        total_chunks=total_chunks,
        message=f"Deleted '{safe_name}' and rebuilt index ({total_chunks} chunks across {len(docs)} documents).",
    )


STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_file))
