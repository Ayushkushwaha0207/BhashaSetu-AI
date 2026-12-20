"""Hybrid BM25 + ChromaDB RAG engine with Responsible AI confidence guardrail."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from pathlib import Path
from typing import Any, Literal

import chromadb
import httpx
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.services.ingestion import DocumentChunk, IngestedChapter

logger = logging.getLogger("bhashasetu")

TEACHER_NOTICE_BILINGUAL = (
    "यह जानकारी आपके अपलोड किए गए नोट्स में स्पष्ट नहीं है — कृपया अपने teacher से confirm करें। "
    "(Uncertain from uploaded notes — check with your teacher.)"
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "is",
        "of",
        "in",
        "a",
        "an",
        "to",
        "and",
        "for",
        "what",
        "explain",
        "define",
        "analysis",
        "description",
        "introduction",
        "summary",
        "overview",
        "example",
        "question",
        "answer",
        "chapter",
        "topic",
        "concept",
        "kya",
        "hai",
        "ka",
        "ke",
        "ki",
        "mein",
        "ko",
        "se",
        "aur",
        "क्या",
        "है",
        "का",
        "के",
        "की",
        "में",
        "को",
        "से",
        "और",
        "बताओ",
        "समझाओ",
    }
)

ASYMPTOTIC_EXPR_RE = re.compile(r"\b[oθω]\(\s*[a-z0-9\s\^\*\+\-\/]+\s*\)")
LANG_PLUS_RE = re.compile(r"\b[a-z]+\+\+|\b[a-z]+#")
COMPACT_EQ_RE = re.compile(
    r"\b([a-z][a-z0-9_]{0,3})\s*=\s*([a-z0-9_][a-z0-9_\^\*\/]{0,8})\b"
)
INDEXED_ARRAY_RE = re.compile(r"\b[a-z]{1,4}\[[a-z0-9_+\-]+\]")
FACTORIAL_RE = re.compile(r"\b[a-z0-9]+!")
POWER_EXPR_RE = re.compile(r"\b[a-z0-9]+\^[a-z0-9]+")
WORD_OR_DEVANAGARI_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*|[\u0900-\u097f]+")
OPERATOR_ADJ_VAR_RE = re.compile(
    r"(?:(?<=[=^*/+\-(\[!])([a-z])|([a-z])(?=[=^*/+\-)\]!]))"
)


class RAGError(Exception):
    """Structured exception raised during RAG indexing or retrieval."""

    def __init__(self, error_code: str, message: str) -> None:
        self.error_code = error_code
        self.message = message
        super().__init__(f"{error_code}: {message}")


class RetrievedChunk(BaseModel):
    """Ranked hybrid retrieval result chunk with dense, BM25, and RRF scores."""

    chunkId: str
    chapterId: str
    section: str
    page: int = Field(..., ge=1)
    pageEnd: int = Field(..., ge=1)
    text: str
    denseScore: float = Field(..., ge=0.0, le=1.0)
    bm25Score: float = Field(..., ge=0.0)
    rrfScore: float = Field(..., ge=0.0)


class RetrievalResult(BaseModel):
    """Grounded retrieval bundle with calibrated Responsible AI confidence status."""

    chapterId: str
    chunks: list[RetrievedChunk]
    topSimilarity: float = Field(..., ge=0.0, le=1.0)
    topDenseSimilarity: float = Field(..., ge=0.0, le=1.0)
    bm25Coverage: float = Field(..., ge=0.0, le=1.0)
    lowConfidence: bool
    teacherNotice: str | None = None
    embeddingBackend: Literal["sarvam_embeddinggemma2", "local_hash_fallback"]


def tokenize_stem(text: str) -> list[str]:
    """Tokenize English/Devanagari STEM text while preserving equations and code symbols."""
    stripped = text.strip()
    if not stripped:
        return []

    lowered = stripped.lower()
    expr_tokens: list[str] = []

    for match in ASYMPTOTIC_EXPR_RE.finditer(lowered):
        normalized = re.sub(r"\s+", " ", match.group(0)).strip()
        expr_tokens.append(normalized)

    for match in LANG_PLUS_RE.finditer(lowered):
        expr_tokens.append(match.group(0))

    for match in COMPACT_EQ_RE.finditer(lowered):
        expr_tokens.append(f"{match.group(1)}={match.group(2)}")

    for match in INDEXED_ARRAY_RE.finditer(lowered):
        expr_tokens.append(match.group(0))

    for match in FACTORIAL_RE.finditer(lowered):
        expr_tokens.append(match.group(0))

    for match in POWER_EXPR_RE.finditer(lowered):
        expr_tokens.append(match.group(0))

    word_tokens: list[str] = []
    for match in WORD_OR_DEVANAGARI_RE.finditer(lowered):
        tok = match.group(0)
        if len(tok) >= 2:
            word_tokens.append(tok)

    for match in OPERATOR_ADJ_VAR_RE.finditer(lowered):
        var = match.group(1) or match.group(2)
        if var:
            word_tokens.append(var)

    all_tokens = expr_tokens + word_tokens
    if not all_tokens:
        # Fallback to character/symbol split so non-empty text never yields empty tokens
        all_tokens = [part for part in lowered.split() if part]

    filtered = [tok for tok in all_tokens if tok not in STOPWORDS]
    return filtered if filtered else all_tokens


class LocalHashEmbeddingFunction:
    """Deterministic offline hash-projection embedder (zero external model downloads)."""

    dim: int = 256
    backend_name: Literal["local_hash_fallback"] = "local_hash_fallback"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def name(self) -> str:
        return f"local_hash_fallback_{self.dim}d"

    def _hash_bucket(self, key: str) -> tuple[int, float]:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return bucket, sign

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        unique_tokens = list(dict.fromkeys(tokenize_stem(text)))
        seen_grams: set[str] = set()

        for tok in unique_tokens:
            bucket, sign = self._hash_bucket(f"w:{tok}")
            vec[bucket] += 2.0 * sign

            for n in (3, 4):
                if len(tok) < n:
                    continue
                for idx in range(len(tok) - n + 1):
                    gram = tok[idx : idx + n]
                    if gram in seen_grams:
                        continue
                    seen_grams.add(gram)
                    g_bucket, g_sign = self._hash_bucket(f"g:{gram}")
                    vec[g_bucket] += 1.0 * g_sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            fallback = [0.0] * self.dim
            fallback[0] = 1.0
            return fallback
        return [v / norm for v in vec]

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_single(item) for item in input]


class SarvamEmbeddingFunction:
    """Sarvam EmbeddingGemma 2 HTTP embedding provider with 32-item batching."""

    dim: int = 768
    backend_name: Literal["sarvam_embeddinggemma2"] = "sarvam_embeddinggemma2"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        embeddings_url: str | None = None,
        dim: int = 768,
        http_client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.SARVAM_API_KEY).strip()
        self.model = model or settings.EMBEDDING_MODEL
        self.embeddings_url = embeddings_url or settings.SARVAM_EMBEDDINGS_URL
        self.dim = dim
        self._http_client = http_client

    def name(self) -> str:
        return f"sarvam_{self.model}_{self.dim}d"

    def _embed_batch(
        self, client: httpx.Client, batch: list[str]
    ) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": batch}

        try:
            response = client.post(
                self.embeddings_url,
                headers=headers,
                json=payload,
                timeout=25.0,
            )
        except httpx.HTTPError as exc:
            raise RAGError(
                "EMBEDDING_API_ERROR",
                f"Sarvam embeddings request failed: {type(exc).__name__}",
            ) from exc

        if response.status_code != 200:
            raise RAGError(
                "EMBEDDING_API_ERROR",
                f"Sarvam embeddings API returned HTTP {response.status_code}.",
            )

        try:
            body = response.json()
            items = sorted(body["data"], key=lambda item: item["index"])
            vectors = [[float(val) for val in item["embedding"]] for item in items]
        except Exception as exc:
            raise RAGError(
                "EMBEDDING_API_ERROR",
                f"Malformed Sarvam embeddings response: {type(exc).__name__}",
            ) from exc

        if len(vectors) != len(batch):
            raise RAGError(
                "EMBEDDING_API_ERROR",
                "Sarvam embeddings count mismatch against batch size.",
            )
        for vec in vectors:
            if len(vec) != self.dim:
                raise RAGError(
                    "EMBEDDING_DIM_MISMATCH",
                    f"Expected {self.dim}-dim embedding, got {len(vec)}.",
                )
        return vectors

    def __call__(self, input: list[str]) -> list[list[float]]:
        if not input:
            return []
        if not self.api_key:
            raise RAGError(
                "EMBEDDING_API_ERROR", "SARVAM_API_KEY is not configured."
            )

        all_vectors: list[list[float]] = []
        if self._http_client is not None:
            for start in range(0, len(input), 32):
                all_vectors.extend(
                    self._embed_batch(self._http_client, input[start : start + 32])
                )
            return all_vectors

        with httpx.Client(timeout=25.0) as client:
            for start in range(0, len(input), 32):
                all_vectors.extend(
                    self._embed_batch(client, input[start : start + 32])
                )
        return all_vectors


class ChapterRAGStore:
    """Hybrid ChromaDB + BM25Okapi store with dimension-safe collections and RRF."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        chunk_store_dir: str | Path | None = None,
        prefer_sarvam_embeddings: bool = True,
        embedding_fn: Any = None,
        confidence_threshold: float | None = None,
        use_ephemeral_chroma: bool = False,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(
            persist_dir if persist_dir is not None else settings.CHROMA_PERSIST_DIR
        )
        self.chunk_store_dir = Path(
            chunk_store_dir
            if chunk_store_dir is not None
            else settings.CHUNK_STORE_DIR
        )
        self.prefer_sarvam_embeddings = prefer_sarvam_embeddings
        self._custom_embedding_fn = embedding_fn
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.CONFIDENCE_THRESHOLD
        )
        self.use_ephemeral_chroma = use_ephemeral_chroma

        self._chroma_client: Any = None
        self._local_fallback = LocalHashEmbeddingFunction()
        self._chapter_indices: dict[str, dict[str, Any]] = {}

    def _get_chroma_client(self) -> Any:
        if self._chroma_client is None:
            chroma_settings = ChromaSettings(anonymized_telemetry=False)
            if self.use_ephemeral_chroma:
                self._chroma_client = chromadb.EphemeralClient(settings=chroma_settings)
            else:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._chroma_client = chromadb.PersistentClient(
                    path=str(self.persist_dir),
                    settings=chroma_settings,
                )
        return self._chroma_client

    def _select_embedding_provider(self) -> Any:
        if self._custom_embedding_fn is not None:
            return self._custom_embedding_fn
        settings = get_settings()
        if self.prefer_sarvam_embeddings and settings.sarvam_key_configured:
            return SarvamEmbeddingFunction()
        return self._local_fallback

    @staticmethod
    def _infer_backend_name(
        provider: Any, dim: int
    ) -> Literal["sarvam_embeddinggemma2", "local_hash_fallback"]:
        backend = getattr(provider, "backend_name", None)
        if backend in ("sarvam_embeddinggemma2", "local_hash_fallback"):
            return backend
        return "sarvam_embeddinggemma2" if dim == 768 else "local_hash_fallback"

    @staticmethod
    def _collection_name(chapter_id: str, dim: int) -> str:
        suffix = f"_{dim}d"
        prefix = "ch_"
        max_core = 63 - len(prefix) - len(suffix)
        safe_core = re.sub(r"[^a-zA-Z0-9_-]+", "_", chapter_id).strip("_-")
        safe_core = (safe_core[:max_core].strip("_-")) or "chapter"
        name = f"{prefix}{safe_core}{suffix}"
        if len(name) < 3:
            name = f"ch_{safe_core}_col{suffix}"
        return name[:63]

    def _embed_with_fallback(
        self, provider: Any, texts: list[str]
    ) -> tuple[list[list[float]], Any]:
        try:
            vectors = provider(texts)
            if not vectors or len(vectors) != len(texts):
                raise RAGError(
                    "EMBEDDING_API_ERROR",
                    "Embedding provider returned unexpected vector count.",
                )
            return vectors, provider
        except Exception as exc:
            if provider is self._local_fallback:
                raise
            error_code = (
                exc.error_code
                if isinstance(exc, RAGError)
                else "EMBEDDING_FALLBACK"
            )
            logger.warning(
                "rag_embedding_fallback",
                extra={
                    "event": "rag_embedding_fallback",
                    "error_code": error_code,
                },
            )
            return self._local_fallback(texts), self._local_fallback

    def index_chapter(
        self, ingested: IngestedChapter, persist_chunks: bool = True
    ) -> int:
        """Index chapter chunks into ChromaDB + BM25 and optionally persist JSON."""
        if not ingested.chunks:
            raise RAGError(
                "EMPTY_CHUNKS",
                f"Chapter '{ingested.chapterId}' contains zero chunks to index.",
            )

        started = time.monotonic()
        texts = [f"{chunk.section}\n{chunk.text}" for chunk in ingested.chunks]
        provider = self._select_embedding_provider()
        embeddings, active_provider = self._embed_with_fallback(provider, texts)

        dim = len(embeddings[0])
        backend_name = self._infer_backend_name(active_provider, dim)
        collection_name = self._collection_name(ingested.chapterId, dim)

        client = self._get_chroma_client()
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

        ids = [chunk.chunkId for chunk in ingested.chunks]
        metadatas = [
            {
                "chapterId": chunk.chapterId,
                "chunkId": chunk.chunkId,
                "section": chunk.section,
                "page": int(chunk.page),
                "pageEnd": int(chunk.pageEnd),
            }
            for chunk in ingested.chunks
        ]

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=[chunk.text for chunk in ingested.chunks],
            metadatas=metadatas,
        )

        tokenized_corpus = [
            tokenize_stem(f"{chunk.section} {chunk.text}")
            for chunk in ingested.chunks
        ]
        bm25 = BM25Okapi(tokenized_corpus)

        self._chapter_indices[ingested.chapterId] = {
            "bm25": bm25,
            "chunks": list(ingested.chunks),
            "chunk_token_sets": [set(toks) for toks in tokenized_corpus],
            "provider": active_provider,
            "collection_name": collection_name,
            "backend": backend_name,
        }

        if persist_chunks:
            self.chunk_store_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.chunk_store_dir / f"{ingested.chapterId}.chunks.json"
            out_file.write_text(ingested.model_dump_json(indent=2), encoding="utf-8")

        latency_ms = round((time.monotonic() - started) * 1000, 2)
        logger.info(
            "rag_chapter_indexed",
            extra={
                "event": (
                    f"rag_chapter_indexed chunks={len(ingested.chunks)} "
                    f"backend={backend_name}"
                ),
                "latency_ms": latency_ms,
            },
        )
        return len(ingested.chunks)

    def hydrate_from_disk(self) -> int:
        """Rebuild BM25 and ChromaDB indices from persisted ``*.chunks.json`` files."""
        if not self.chunk_store_dir.exists():
            return 0

        hydrated = 0
        for json_path in sorted(self.chunk_store_dir.glob("*.chunks.json")):
            try:
                raw_json = json_path.read_text(encoding="utf-8")
                ingested = IngestedChapter.model_validate_json(raw_json)
                self.index_chapter(ingested, persist_chunks=False)
                hydrated += 1
            except Exception:
                logger.warning(
                    "rag_hydration_skip_corrupt",
                    extra={
                        "event": "rag_hydration_skip_corrupt",
                        "error_code": "HYDRATION_CORRUPT_FILE",
                    },
                )
        return hydrated

    def _ensure_chapter_loaded(self, chapter_id: str) -> dict[str, Any]:
        if chapter_id in self._chapter_indices:
            return self._chapter_indices[chapter_id]

        candidate = self.chunk_store_dir / f"{chapter_id}.chunks.json"
        if candidate.is_file():
            try:
                ingested = IngestedChapter.model_validate_json(
                    candidate.read_text(encoding="utf-8")
                )
                self.index_chapter(ingested, persist_chunks=False)
                if chapter_id in self._chapter_indices:
                    return self._chapter_indices[chapter_id]
            except Exception as exc:
                raise RAGError(
                    "CORRUPT_CHUNK_STORE",
                    f"Persisted chunk file for '{chapter_id}' is invalid.",
                ) from exc

        raise RAGError(
            "CHAPTER_NOT_INDEXED",
            f"Chapter '{chapter_id}' is not indexed.",
        )

    def retrieve(
        self,
        chapter_id: str,
        query: str,
        top_k: int = 4,
        threshold: float | None = None,
    ) -> RetrievalResult:
        """Run hybrid dense + BM25 RRF retrieval with calibrated confidence guardrail."""
        if not query or not query.strip():
            raise RAGError("EMPTY_QUERY", "Retrieval query must not be empty.")

        started = time.monotonic()
        entry = self._ensure_chapter_loaded(chapter_id)
        chunks: list[DocumentChunk] = entry["chunks"]
        chunk_token_sets: list[set[str]] = entry["chunk_token_sets"]
        bm25: BM25Okapi = entry["bm25"]
        provider = entry["provider"]
        collection_name: str = entry["collection_name"]
        backend_name: Literal["sarvam_embeddinggemma2", "local_hash_fallback"] = entry[
            "backend"
        ]

        # Embed query using the chapter's active provider; if Sarvam fails mid-session,
        # re-index this chapter seamlessly into the 256-dim local fallback collection.
        try:
            query_vecs = provider([query])
            if not query_vecs:
                raise RAGError("EMBEDDING_API_ERROR", "Empty query embedding.")
        except Exception:
            if provider is self._local_fallback:
                raise
            logger.warning(
                "rag_embedding_fallback",
                extra={
                    "event": "rag_embedding_fallback",
                    "error_code": "EMBEDDING_QUERY_FALLBACK",
                },
            )
            re_texts = [f"{c.section}\n{c.text}" for c in chunks]
            re_vecs = self._local_fallback(re_texts)
            col_256 = self._collection_name(chapter_id, self._local_fallback.dim)
            client = self._get_chroma_client()
            col_obj = client.get_or_create_collection(
                name=col_256,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
            col_obj.upsert(
                ids=[c.chunkId for c in chunks],
                embeddings=re_vecs,
                documents=[c.text for c in chunks],
                metadatas=[
                    {
                        "chapterId": c.chapterId,
                        "chunkId": c.chunkId,
                        "section": c.section,
                        "page": int(c.page),
                        "pageEnd": int(c.pageEnd),
                    }
                    for c in chunks
                ],
            )
            provider = self._local_fallback
            collection_name = col_256
            backend_name = "local_hash_fallback"
            entry["provider"] = provider
            entry["collection_name"] = collection_name
            entry["backend"] = backend_name
            query_vecs = self._local_fallback([query])

        client = self._get_chroma_client()
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

        n_results = min(max(top_k * 2, 6), len(chunks))
        chroma_res = collection.query(
            query_embeddings=query_vecs,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        dense_scores_by_id: dict[str, float] = {}
        dense_rank_by_id: dict[str, int] = {}
        res_ids = (chroma_res.get("ids") or [[]])[0]
        res_distances = (chroma_res.get("distances") or [[]])[0]

        dense_pairs = [
            (cid, max(0.0, min(1.0, 1.0 - float(dist))))
            for cid, dist in zip(res_ids, res_distances)
        ]
        dense_pairs.sort(key=lambda pair: pair[1], reverse=True)
        for rank, (cid, sim) in enumerate(dense_pairs, start=1):
            dense_scores_by_id[cid] = sim
            dense_rank_by_id[cid] = rank

        query_tokens = tokenize_stem(query)
        raw_bm25 = (
            bm25.get_scores(query_tokens) if query_tokens else [0.0] * len(chunks)
        )
        bm25_scores_by_id: dict[str, float] = {
            chunk.chunkId: max(0.0, float(score))
            for chunk, score in zip(chunks, raw_bm25)
        }
        positive_bm25 = sorted(
            ((cid, sc) for cid, sc in bm25_scores_by_id.items() if sc > 0.0),
            key=lambda pair: pair[1],
            reverse=True,
        )
        bm25_rank_by_id: dict[str, int] = {
            cid: rank for rank, (cid, _) in enumerate(positive_bm25, start=1)
        }

        chunk_by_idx = {chunk.chunkId: idx for idx, chunk in enumerate(chunks)}
        scored_items: list[tuple[DocumentChunk, float, float, float]] = []
        for chunk in chunks:
            cid = chunk.chunkId
            d_score = dense_scores_by_id.get(cid, 0.0)
            b_score = bm25_scores_by_id.get(cid, 0.0)

            d_term = (
                1.0 / (60 + dense_rank_by_id[cid])
                if cid in dense_rank_by_id
                else 0.0
            )
            b_term = (
                1.0 / (60 + bm25_rank_by_id[cid])
                if cid in bm25_rank_by_id
                else 0.0
            )
            rrf_score = d_term + b_term
            if rrf_score > 0.0 or cid in dense_scores_by_id:
                scored_items.append((chunk, d_score, b_score, rrf_score))

        scored_items.sort(key=lambda item: (item[3], item[1]), reverse=True)
        top_items = scored_items[:top_k]

        retrieved_chunks = [
            RetrievedChunk(
                chunkId=chunk.chunkId,
                chapterId=chunk.chapterId,
                section=chunk.section,
                page=chunk.page,
                pageEnd=chunk.pageEnd,
                text=chunk.text,
                denseScore=round(d_score, 6),
                bm25Score=round(b_score, 6),
                rrfScore=round(rrf_score, 6),
            )
            for chunk, d_score, b_score, rrf_score in top_items
        ]

        top_dense_sim = max((c.denseScore for c in retrieved_chunks), default=0.0)

        unique_q_tokens = set(query_tokens)
        if unique_q_tokens and top_items:
            best_cov = 0.0
            for chunk, _, _, _ in top_items:
                c_idx = chunk_by_idx[chunk.chunkId]
                overlap = len(unique_q_tokens & chunk_token_sets[c_idx]) / len(
                    unique_q_tokens
                )
                if overlap > best_cov:
                    best_cov = overlap
            bm25_coverage = round(min(1.0, best_cov), 4)
        else:
            bm25_coverage = 0.0

        if backend_name == "local_hash_fallback":
            # Local hash vectors dilute cosine similarity ~1/sqrt(N) on long chunks;
            # weight exact lexical STEM coverage higher when operating in fallback mode.
            blended_sim = 0.45 * top_dense_sim + 0.55 * bm25_coverage
            top_similarity = round(max(top_dense_sim, blended_sim), 4)
        else:
            # EmbeddingGemma 2 exhibits an isotropic cosine baseline (~0.53-0.66 for
            # unrelated prose vs ~0.72-0.83 for in-syllabus STEM/Hindi queries).
            # Rescale [0.40, 0.90] -> [0.0, 1.0] so out-of-syllabus queries stay
            # <=0.53 and Hindi/English in-syllabus queries stay >=0.64.
            calibrated_dense = max(
                0.0, min(1.0, (top_dense_sim - 0.40) / 0.50)
            )
            blended_sim = 0.65 * calibrated_dense + 0.35 * bm25_coverage
            top_similarity = round(max(calibrated_dense, blended_sim), 4)
        eff_threshold = (
            threshold if threshold is not None else self.confidence_threshold
        )
        low_confidence = top_similarity < eff_threshold
        teacher_notice = TEACHER_NOTICE_BILINGUAL if low_confidence else None

        latency_ms = round((time.monotonic() - started) * 1000, 2)
        logger.info(
            "rag_retrieve",
            extra={
                "event": (
                    f"rag_retrieve returned={len(retrieved_chunks)} "
                    f"low_confidence={low_confidence} backend={backend_name}"
                ),
                "latency_ms": latency_ms,
            },
        )

        return RetrievalResult(
            chapterId=chapter_id,
            chunks=retrieved_chunks,
            topSimilarity=top_similarity,
            topDenseSimilarity=round(top_dense_sim, 4),
            bm25Coverage=bm25_coverage,
            lowConfidence=low_confidence,
            teacherNotice=teacher_notice,
            embeddingBackend=backend_name,
        )

    def has_chapter(self, chapter_id: str) -> bool:
        """Return True if ``chapter_id`` is loaded in memory or persisted on disk."""
        if chapter_id in self._chapter_indices:
            return True
        return (self.chunk_store_dir / f"{chapter_id}.chunks.json").is_file()

    def list_indexed_chapters(self) -> list[str]:
        """Return sorted list of in-memory indexed chapter IDs."""
        return sorted(self._chapter_indices.keys())

    def get_chapter_chunks(self, chapter_id: str) -> list[DocumentChunk]:
        """Return ordered ``DocumentChunk`` list for an indexed chapter."""
        entry = self._ensure_chapter_loaded(chapter_id)
        return list(entry["chunks"])


_rag_store_singleton: ChapterRAGStore | None = None


def get_rag_store() -> ChapterRAGStore:
    """Return the process-wide ``ChapterRAGStore`` singleton."""
    global _rag_store_singleton
    if _rag_store_singleton is None:
        _rag_store_singleton = ChapterRAGStore()
    return _rag_store_singleton


def reset_rag_store() -> None:
    """Reset the ``ChapterRAGStore`` singleton (for isolated test teardown)."""
    global _rag_store_singleton
    _rag_store_singleton = None
