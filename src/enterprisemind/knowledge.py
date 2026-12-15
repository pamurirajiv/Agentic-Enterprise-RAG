import base64
import hashlib
import io
import re
import uuid
from pathlib import Path

import chromadb
import pymupdf
from docx import Document as WordDocument
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings
from .models import Principal
from .store import Store, utcnow

ALLOWED_SUFFIXES = {".pdf", ".docx", ".md", ".txt", ".png", ".jpg", ".jpeg"}
DEPARTMENT_PATTERN = re.compile(
    r"(?:affected\s+departments?|departments?)\s*:\s*([^\n.]{2,160})", re.IGNORECASE
)
HEADING_PATTERN = re.compile(r"(?m)^(#{1,6}\s+.+|\d+(?:\.\d+)*[.)]?\s+[A-Z][^\n]{3,90})$")


def allowed(principal: Principal, audience: str, classification: str) -> bool:
    if classification == "restricted" and principal.role != "admin":
        return False
    return audience == "all" or audience == principal.role or principal.role == "admin"


class KnowledgeBase:
    def __init__(
        self, settings: Settings, store: Store, embeddings=None, collection=None, llm=None
    ):
        self.settings = settings
        self.store = store
        self.embeddings = embeddings or GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key,
        )
        name = (
            "knowledge_" + hashlib.sha256(settings.gemini_embedding_model.encode()).hexdigest()[:12]
        )
        self.collection = collection or chromadb.PersistentClient(
            path=str(settings.chroma_path)
        ).get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        self.llm = llm or ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.gemini_api_key,
            temperature=0,
            max_retries=2,
        )

    def _vision(self, image: bytes, mime: str) -> str:
        encoded = base64.b64encode(image).decode()
        result = self.llm.invoke(
            [
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": "Transcribe all visible text, then describe the diagram or image precisely. Preserve labels, relationships and numbers. Do not infer unseen details.",
                        },
                        {"type": "image_url", "image_url": f"data:{mime};base64,{encoded}"},
                    ]
                )
            ]
        )
        if isinstance(result.content, str):
            return result.content
        return "\n".join(part.get("text", "") for part in result.content if isinstance(part, dict))

    def extract(self, filename: str, data: bytes) -> list[tuple[int | None, str]]:
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise ValueError(f"Unsupported file type: {suffix}")
        if suffix == ".pdf":
            pages = []
            with pymupdf.open(stream=data, filetype="pdf") as pdf:
                if len(pdf) > 300:
                    raise ValueError("PDF exceeds 300 pages")
                for index, page in enumerate(pdf):
                    text = page.get_text(sort=True).strip()
                    if len(text) < 40:
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                        text = self._vision(pix.tobytes("png"), "image/png")
                    pages.append((index + 1, text))
            return pages
        if suffix == ".docx":
            document = WordDocument(io.BytesIO(data))
            parts = [p.text for p in document.paragraphs if p.text.strip()]
            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text.replace("\n", " ") for cell in row.cells))
            return [(None, "\n\n".join(parts))]
        if suffix in {".png", ".jpg", ".jpeg"}:
            return [(None, self._vision(data, "image/png" if suffix == ".png" else "image/jpeg"))]
        return [(None, data.decode("utf-8-sig"))]

    def _chunk(self, pages: list[tuple[int | None, str]]) -> list[dict]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1100,
            chunk_overlap=140,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = []
        for page, text in pages:
            if not text.strip():
                continue
            positions = list(HEADING_PATTERN.finditer(text))
            sections = []
            if positions:
                if positions[0].start() > 0:
                    sections.append(("Overview", text[: positions[0].start()]))
                for i, match in enumerate(positions):
                    end = positions[i + 1].start() if i + 1 < len(positions) else len(text)
                    sections.append((match.group().strip("# "), text[match.start() : end]))
            else:
                sections = [("Overview", text)]
            for heading, body in sections:
                for part in splitter.split_text(body):
                    chunks.append({"section": heading[:120], "page": page, "content": part})
        return chunks

    def ingest(
        self,
        principal: Principal,
        filename: str,
        data: bytes,
        *,
        title: str,
        source: str,
        version: str,
        audience: str,
        classification: str,
    ) -> dict:
        if not data or len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise ValueError("Empty file or upload size limit exceeded")
        if audience not in {"all", "employee", "it", "compliance", "analyst", "approver", "admin"}:
            raise ValueError("Invalid audience")
        if classification not in {"internal", "restricted"}:
            raise ValueError("Invalid classification")
        if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
            raise ValueError("Unsupported file type")
        digest = hashlib.sha256(data).hexdigest()
        existing = self.store.find_document(principal.tenant, source, version)
        if existing:
            if existing["sha256"] == digest:
                return {"id": existing["id"], "chunks": existing["chunks"], "status": "unchanged"}
            raise ValueError(
                "Source and version already exist with different content; use a new version"
            )
        pages = self.extract(filename, data)
        chunks = self._chunk(pages)
        if not chunks:
            raise ValueError("No extractable content")
        if len(chunks) > self.settings.max_chunks_per_document:
            raise ValueError("Document exceeds chunk limit")
        doc_id = str(uuid.uuid4())
        for ordinal, item in enumerate(chunks):
            item.update(
                id=f"{doc_id}:{ordinal}",
                document_id=doc_id,
                tenant=principal.tenant,
                ordinal=ordinal,
            )
        text = "\n".join(p[1] for p in pages)
        departments = []
        for match in DEPARTMENT_PATTERN.finditer(text):
            departments += [
                d.strip() for d in re.split(r",|;|\band\b", match.group(1)) if d.strip()
            ]
        document = {
            "id": doc_id,
            "tenant": principal.tenant,
            "title": title,
            "source": source,
            "version": version,
            "audience": audience,
            "classification": classification,
            "sha256": digest,
            "chunks": len(chunks),
            "created_at": utcnow(),
        }
        # Vector write precedes SQLite commit. A failed SQLite commit is compensated below.
        ids = [c["id"] for c in chunks]
        try:
            for start in range(0, len(chunks), 32):
                batch = chunks[start : start + 32]
                vectors = self.embeddings.embed_documents([c["content"] for c in batch])
                self.collection.upsert(
                    ids=[c["id"] for c in batch],
                    embeddings=vectors,
                    documents=[c["content"] for c in batch],
                    metadatas=[
                        {
                            "tenant": principal.tenant,
                            "document_id": doc_id,
                            "audience": audience,
                            "classification": classification,
                        }
                        for _ in batch
                    ],
                )
            self.store.save_document(document, chunks, sorted(set(departments)))
        except Exception:
            self.collection.delete(ids=ids)
            raise
        self.store.audit(
            principal.tenant,
            principal.subject,
            "document.ingest",
            doc_id,
            {"source": source, "version": version, "chunks": len(chunks)},
        )
        return {"id": doc_id, "chunks": len(chunks), "status": "indexed"}

    def search(self, principal: Principal, query: str, limit: int = 8) -> list[dict]:
        lexical = self.store.lexical_search(principal.tenant, query, principal.role, limit=40)
        semantic: list[str] = []
        if self.collection.count():
            where = (
                {"tenant": principal.tenant}
                if principal.role == "admin"
                else {
                    "$and": [
                        {"tenant": principal.tenant},
                        {"classification": "internal"},
                        {"$or": [{"audience": "all"}, {"audience": principal.role}]},
                    ]
                }
            )
            result = self.collection.query(
                query_embeddings=[self.embeddings.embed_query(query)],
                n_results=40,
                where=where,
                include=["distances"],
            )
            semantic = result["ids"][0]
        scores: dict[str, float] = {}
        for rank, chunk_id in enumerate(semantic):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank + 1)
        for rank, chunk_id in enumerate(lexical):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank + 1)
        ranked = sorted(scores, key=scores.get, reverse=True)
        chunks = {c["id"]: c for c in self.store.get_chunks(principal.tenant, ranked)}
        visible = [
            chunks[cid]
            for cid in ranked
            if cid in chunks
            and allowed(principal, chunks[cid]["audience"], chunks[cid]["classification"])
        ]
        # Cheap second-stage rerank: term coverage and exact IDs complement fused ranks.
        stopwords = {
            "what",
            "which",
            "where",
            "when",
            "with",
            "from",
            "that",
            "this",
            "about",
            "policy",
            "please",
            "could",
            "would",
            "there",
            "their",
        }
        terms = {t for t in re.findall(r"[\w-]{2,}", query.lower()) if t not in stopwords}
        codes = set(re.findall(r"\binc-\d+\b", query.lower()))

        def rerank(item: dict) -> float:
            haystack = f"{item['title']} {item['source']} {item['content']}".lower()
            coverage = sum(t in haystack for t in terms) / max(len(terms), 1)
            exact_code = any(code in haystack for code in codes)
            return scores[item["id"]] * 100 + coverage * 0.75 + int(exact_code)

        visible.sort(key=rerank, reverse=True)
        # Avoid filling the context with near duplicates from a single document.
        selected, per_doc = [], {}
        for item in visible:
            count = per_doc.get(item["document_id"], 0)
            if count < 3:
                selected.append(item)
                per_doc[item["document_id"]] = count + 1
            if len(selected) == limit:
                break
        return selected
