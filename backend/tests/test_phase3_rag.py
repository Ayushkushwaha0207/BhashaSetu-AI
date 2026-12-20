"""Phase 3 deterministic offline unit tests for Hybrid RAG and Confidence Guardrail."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from app.services.ingestion import DocumentChunk, IngestedChapter
from app.services.rag import (
    TEACHER_NOTICE_BILINGUAL,
    ChapterRAGStore,
    LocalHashEmbeddingFunction,
    RAGError,
    SarvamEmbeddingFunction,
    tokenize_stem,
)


def _sample_ingested_chapter(chapter_id: str = "cs-phy-demo-001") -> IngestedChapter:
    chunks = [
        DocumentChunk(
            chunkId=f"{chapter_id}_c000",
            chapterId=chapter_id,
            chapterTitle="Algorithms & Mechanics",
            section="1.1 Recursion",
            page=1,
            pageEnd=1,
            text=(
                "A recursive function calls itself and requires a base case "
                "to terminate cleanly without stack overflow."
            ),
            charCount=101,
            hasEquation=False,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c001",
            chapterId=chapter_id,
            chapterTitle="Algorithms & Mechanics",
            section="1.2 Newton's Second Law",
            page=2,
            pageEnd=2,
            text="Newton's second law relates net force, mass, and acceleration as F = ma.",
            charCount=72,
            hasEquation=True,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c002",
            chapterId=chapter_id,
            chapterTitle="Algorithms & Mechanics",
            section="1.3 Time Complexity",
            page=3,
            pageEnd=3,
            text="Merge sort divides an array recursively and achieves O(n log n) time complexity.",
            charCount=81,
            hasEquation=True,
            hasCode=False,
        ),
    ]
    return IngestedChapter(
        chapterId=chapter_id,
        title="Algorithms & Mechanics",
        filename="algo_mechanics.pdf",
        pageCount=3,
        parserUsed="pymupdf_fallback",
        fallbackReason="test_fixture",
        chunks=chunks,
    )


def test_stem_tokenizer_preserves_math_code_and_devanagari() -> None:
    tokens = tokenize_stem(
        "Explain O(n log n), O(n^2), C++, F = ma, dp[i], n!, k_b recursion और संवेग तथा त्वरण क्या है"
    )
    assert "o(n log n)" in tokens
    assert "o(n^2)" in tokens
    assert "c++" in tokens
    assert "f=ma" in tokens
    assert "dp[i]" in tokens
    assert "n!" in tokens
    assert "k_b" in tokens
    assert "recursion" in tokens
    assert "संवेग" in tokens
    assert "त्वरण" in tokens
    assert "explain" not in tokens
    assert "क्या" not in tokens
    assert "है" not in tokens

    stopword_only = tokenize_stem("what is the")
    assert len(stopword_only) > 0

    oos_tokens = tokenize_stem("Shakespeare Macbeth sonnet analysis")
    assert "shakespeare" in oos_tokens
    assert "macbeth" in oos_tokens
    assert "sonnet" in oos_tokens
    assert "analysis" not in oos_tokens


def test_index_and_retrieve_exact_stem_formula_and_citations(tmp_path: Path) -> None:
    chapter = _sample_ingested_chapter("cs-phy-test2")
    store = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    count = store.index_chapter(chapter, persist_chunks=False)
    assert count == 3

    result = store.retrieve(chapter.chapterId, "O(n log n) merge sort", top_k=3)
    assert len(result.chunks) == 3
    assert result.chunks[0].section == "1.3 Time Complexity"
    assert result.chunks[0].page == 3
    assert result.lowConfidence is False
    assert result.teacherNotice is None
    assert result.embeddingBackend == "local_hash_fallback"


def test_hybrid_rrf_combines_dense_and_bm25_signals(tmp_path: Path) -> None:
    chapter_id = "rrf-fusion-test"
    chunks = [
        DocumentChunk(
            chunkId=f"{chapter_id}_c000",
            chapterId=chapter_id,
            chapterTitle="Graph Algorithms",
            section="2.1 Overview",
            page=1,
            pageEnd=1,
            text="Graph traversal overview using adjacency lists.",
            charCount=48,
            hasEquation=False,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c001",
            chapterId=chapter_id,
            chapterTitle="Graph Algorithms",
            section="2.2 Dijkstra Algorithm",
            page=2,
            pageEnd=2,
            text="Dijkstra shortest path algorithm uses a min priority queue.",
            charCount=59,
            hasEquation=False,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c002",
            chapterId=chapter_id,
            chapterTitle="Graph Algorithms",
            section="2.3 Bellman Ford",
            page=3,
            pageEnd=3,
            text="Bellman Ford relaxes edges iteratively for shortest distances.",
            charCount=62,
            hasEquation=False,
            hasCode=False,
        ),
        DocumentChunk(
            chunkId=f"{chapter_id}_c003",
            chapterId=chapter_id,
            chapterTitle="Graph Algorithms",
            section="2.4 Spanning Trees",
            page=4,
            pageEnd=4,
            text="Kruskal builds a minimum spanning forest.",
            charCount=41,
            hasEquation=False,
            hasCode=False,
        ),
    ]
    chapter = IngestedChapter(
        chapterId=chapter_id,
        title="Graph Algorithms",
        filename="graphs.pdf",
        pageCount=4,
        parserUsed="pymupdf_fallback",
        chunks=chunks,
    )

    # Custom embedder: chunk c000 gets rank #1 dense, chunk c001 gets rank #2 dense + #1 BM25.
    class ControlledEmbedder:
        dim = 4
        backend_name = "local_hash_fallback"

        def __call__(self, input: list[str]) -> list[list[float]]:
            vecs = []
            for text in input:
                if "Overview" in text:
                    vecs.append([1.0, 0.0, 0.0, 0.0])  # dense rank 1 for query
                elif "Dijkstra" in text:
                    vecs.append([0.8, 0.6, 0.0, 0.0])  # dense rank 2 for query
                elif "Bellman" in text:
                    vecs.append([0.0, 0.0, 1.0, 0.0])
                elif "Spanning" in text:
                    vecs.append([0.0, 0.0, 0.0, 1.0])
                else:
                    vecs.append([1.0, 0.0, 0.0, 0.0])  # query vector
            return vecs

    store = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        embedding_fn=ControlledEmbedder(),
    )
    store.index_chapter(chapter, persist_chunks=False)

    result = store.retrieve(chapter_id, "dijkstra shortest path", top_k=3)
    assert result.chunks[0].chunkId == f"{chapter_id}_c001"
    for item in result.chunks:
        assert item.rrfScore > 0
        assert len(item.section) > 0
        assert item.page >= 1


def test_out_of_syllabus_query_triggers_low_confidence_and_teacher_notice(
    tmp_path: Path,
) -> None:
    chapter = _sample_ingested_chapter("cs-phy-oos")
    store = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    store.index_chapter(chapter, persist_chunks=False)

    for off_topic in (
        "Shakespeare Macbeth Act 3 soliloquy medieval poetry",
        "organic chemistry benzene ring nitration",
    ):
        res = store.retrieve(chapter.chapterId, off_topic, top_k=3)
        assert res.lowConfidence is True
        assert res.teacherNotice == TEACHER_NOTICE_BILINGUAL


def test_sarvam_embedding_provider_mocked_and_fallback_on_error(
    tmp_path: Path,
) -> None:
    chapter = _sample_ingested_chapter("sarvam-emb-test")

    # Part A: Mocked 768-dim EmbeddingGemma 2 HTTP response
    mock_http_ok = MagicMock(spec=httpx.Client)

    def _fake_post(url: str, headers=None, json=None, timeout=None):
        texts = json["input"]
        data = []
        for idx, text in enumerate(texts):
            vec = [0.0] * 768
            if "Time Complexity" in text or "O(n log n)" in text:
                vec[0] = 1.0
            else:
                vec[idx % 767 + 1] = 1.0
            data.append({"index": idx, "embedding": vec})
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": data}
        return resp

    mock_http_ok.post.side_effect = _fake_post
    sarvam_ok = SarvamEmbeddingFunction(
        api_key="test-sarvam-key",
        model="embeddinggemma-2",
        http_client=mock_http_ok,
    )
    store_ok = ChapterRAGStore(
        persist_dir=tmp_path / "chroma_a",
        chunk_store_dir=tmp_path / "chunks_a",
        embedding_fn=sarvam_ok,
    )
    store_ok.index_chapter(chapter, persist_chunks=False)
    res_ok = store_ok.retrieve(chapter.chapterId, "O(n log n) merge sort")

    assert mock_http_ok.post.call_count >= 2
    sent_payload = mock_http_ok.post.call_args_list[0].kwargs["json"]
    assert sent_payload["model"] == "embeddinggemma-2"
    assert res_ok.embeddingBackend == "sarvam_embeddinggemma2"
    assert res_ok.chunks[0].section == "1.3 Time Complexity"

    # Part B: Fallback when Sarvam embeddings raises ConnectTimeout
    mock_http_fail = MagicMock(spec=httpx.Client)
    mock_http_fail.post.side_effect = httpx.ConnectTimeout("connection timed out")
    sarvam_fail = SarvamEmbeddingFunction(
        api_key="test-sarvam-key",
        model="embeddinggemma-2",
        http_client=mock_http_fail,
    )
    store_fb = ChapterRAGStore(
        persist_dir=tmp_path / "chroma_b",
        chunk_store_dir=tmp_path / "chunks_b",
        embedding_fn=sarvam_fail,
    )
    indexed = store_fb.index_chapter(chapter, persist_chunks=False)
    assert indexed == 3
    res_fb = store_fb.retrieve(chapter.chapterId, "O(n log n) merge sort")
    assert res_fb.embeddingBackend == "local_hash_fallback"
    assert res_fb.chunks[0].section == "1.3 Time Complexity"


def test_cold_start_hydration_rebuilds_chroma_and_bm25_from_disk(
    tmp_path: Path,
) -> None:
    chapter = _sample_ingested_chapter("cold-start-ch")
    chroma_dir = tmp_path / "chroma"
    chunk_dir = tmp_path / "chunks"

    store1 = ChapterRAGStore(
        persist_dir=chroma_dir,
        chunk_store_dir=chunk_dir,
        prefer_sarvam_embeddings=False,
    )
    store1.index_chapter(chapter, persist_chunks=True)
    assert (chunk_dir / f"{chapter.chapterId}.chunks.json").is_file()

    store2 = ChapterRAGStore(
        persist_dir=chroma_dir,
        chunk_store_dir=chunk_dir,
        prefer_sarvam_embeddings=False,
    )
    assert store2.list_indexed_chapters() == []
    hydrated = store2.hydrate_from_disk()
    assert hydrated == 1
    assert store2.has_chapter(chapter.chapterId) is True

    res = store2.retrieve(chapter.chapterId, "F = ma Newton second law")
    assert res.chunks[0].section == "1.2 Newton's Second Law"
    assert res.chunks[0].page == 2


def test_collection_isolation_across_embedding_dimensions(tmp_path: Path) -> None:
    chapter = _sample_ingested_chapter("dim-iso-ch")
    shared_chroma = tmp_path / "shared_chroma"
    shared_chunks = tmp_path / "shared_chunks"

    class Mock768Embedder:
        dim = 768
        backend_name = "sarvam_embeddinggemma2"

        def __call__(self, input: list[str]) -> list[list[float]]:
            out = []
            for idx, _ in enumerate(input):
                v = [0.0] * 768
                v[idx % 768] = 1.0
                out.append(v)
            return out

    store_768 = ChapterRAGStore(
        persist_dir=shared_chroma,
        chunk_store_dir=shared_chunks,
        embedding_fn=Mock768Embedder(),
    )
    assert store_768.index_chapter(chapter, persist_chunks=False) == 3

    store_256 = ChapterRAGStore(
        persist_dir=shared_chroma,
        chunk_store_dir=shared_chunks,
        embedding_fn=LocalHashEmbeddingFunction(),
    )
    assert store_256.index_chapter(chapter, persist_chunks=False) == 3

    res_768 = store_768.retrieve(chapter.chapterId, "recursion base case")
    res_256 = store_256.retrieve(chapter.chapterId, "recursion base case")
    assert res_768.embeddingBackend == "sarvam_embeddinggemma2"
    assert res_256.embeddingBackend == "local_hash_fallback"
    assert res_256.chunks[0].section == "1.1 Recursion"


def test_missing_chapter_raises_clean_rag_error(tmp_path: Path) -> None:
    store = ChapterRAGStore(
        persist_dir=tmp_path / "chroma",
        chunk_store_dir=tmp_path / "chunks",
        prefer_sarvam_embeddings=False,
    )
    with pytest.raises(RAGError) as exc_info:
        store.retrieve("nonexistent-ch", "recursion")
    assert exc_info.value.error_code == "CHAPTER_NOT_INDEXED"
