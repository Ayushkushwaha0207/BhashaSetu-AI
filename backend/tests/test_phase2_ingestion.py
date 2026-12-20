"""Phase 2 deterministic unit tests for STEM PDF ingestion and semantic chunking."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest

from app.services.ingestion import (
    IngestionError,
    ParsedBlock,
    ParsedPage,
    chunk_parsed_pages,
    ingest_pdf,
    parse_pdf_with_pymupdf,
    split_pdf_into_batches,
    validate_pdf_bytes,
)


def _build_blank_pages_pdf(num_pages: int) -> bytes:
    with fitz.open() as doc:
        for i in range(1, num_pages + 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"Chapter Topic Page {i}", fontsize=12)
        return doc.tobytes()


def _build_3_page_stem_pdf() -> bytes:
    with fitz.open() as doc:
        # Page 1: Title + Section 1.1 Laws of Motion + F = ma
        p1 = doc.new_page()
        p1.insert_text((72, 64), "Classical Mechanics and Algorithms", fontsize=18, fontname="hebo")
        p1.insert_text((72, 104), "Section 1.1 Laws of Motion", fontsize=14, fontname="hebo")
        p1.insert_text(
            (72, 136),
            "Newton's second law states that net force equals mass times acceleration.",
            fontsize=11,
            fontname="helv",
        )
        p1.insert_text((72, 164), "F = ma", fontsize=11, fontname="helv")

        # Page 2: Section 1.2 Recursion + monospace Python block
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Section 1.2 Recursion", fontsize=14, fontname="hebo")
        p2.insert_text(
            (72, 104),
            "A recursive function solves a problem by reducing it toward a base case.",
            fontsize=11,
            fontname="helv",
        )
        p2.insert_text(
            (72, 140),
            "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
            fontsize=10,
            fontname="cour",
        )

        # Page 3: Section 1.3 Time Complexity + O(n log n)
        p3 = doc.new_page()
        p3.insert_text((72, 72), "Section 1.3 Time Complexity", fontsize=14, fontname="hebo")
        p3.insert_text(
            (72, 104),
            "Merge sort divides the array in half at each recursion depth.",
            fontsize=11,
            fontname="helv",
        )
        p3.insert_text((72, 136), "O(n log n)", fontsize=11, fontname="helv")

        return doc.tobytes()


def test_validate_pdf_rejects_invalid_and_empty() -> None:
    with pytest.raises(IngestionError) as empty_exc:
        validate_pdf_bytes(b"")
    assert empty_exc.value.error_code == "EMPTY_PDF"

    with pytest.raises(IngestionError) as header_exc:
        validate_pdf_bytes(b"not a pdf at all")
    assert header_exc.value.error_code == "INVALID_PDF_HEADER"

    with pytest.raises(IngestionError) as corrupt_exc:
        validate_pdf_bytes(b"%PDF-1.7\n%corrupted-body-without-xref")
    assert corrupt_exc.value.error_code == "CORRUPTED_PDF"


def test_split_pdf_into_20_page_batches() -> None:
    pdf_25 = _build_blank_pages_pdf(25)
    batches = split_pdf_into_batches(pdf_25, max_pages_per_batch=20)

    assert len(batches) == 2
    assert batches[0][0] == 1
    assert batches[1][0] == 21

    with fitz.open(stream=batches[0][1], filetype="pdf") as b1:
        assert b1.page_count == 20
    with fitz.open(stream=batches[1][1], filetype="pdf") as b2:
        assert b2.page_count == 5


def test_pymupdf_parser_preserves_headings_equations_and_pages() -> None:
    stem_pdf = _build_3_page_stem_pdf()
    pages = parse_pdf_with_pymupdf(stem_pdf)

    assert [p.page for p in pages] == [1, 2, 3]

    p1_tags = [b.layoutTag for b in pages[0].blocks]
    p1_text = " ".join(b.text for b in pages[0].blocks)
    assert any(tag in {"title", "section-title"} for tag in p1_tags)
    assert "Section 1.1 Laws of Motion" in p1_text
    assert "F = ma" in p1_text
    assert "equation" in p1_tags

    p2_tags = [b.layoutTag for b in pages[1].blocks]
    p2_text = "\n".join(b.text for b in pages[1].blocks)
    assert "section-title" in p2_tags
    assert "code" in p2_tags
    assert "def factorial(n):" in p2_text

    p3_tags = [b.layoutTag for b in pages[2].blocks]
    p3_text = " ".join(b.text for b in pages[2].blocks)
    assert "section-title" in p3_tags
    assert "O(n log n)" in p3_text
    assert "equation" in p3_tags


def test_semantic_chunker_never_splits_code_or_math_blocks() -> None:
    long_code = "```python\n" + "\n".join(
        f"def step_{i}(x):\n    return x + {i}" for i in range(28)
    ) + "\n```"
    assert len(long_code) >= 900

    display_math = "$$\n\\int_0^\\infty e^{-x^2} \\, dx = \\frac{\\sqrt{\\pi}}{2}\n$$"

    pages = [
        ParsedPage(
            page=1,
            blocks=[
                ParsedBlock(layoutTag="section-title", text="2.1 Algorithms and Integrals"),
                ParsedBlock(
                    layoutTag="paragraph",
                    text=" ".join(["Introductory explanation sentence."] * 14),
                ),
                ParsedBlock(layoutTag="paragraph", text=long_code),
            ],
        ),
        ParsedPage(
            page=2,
            blocks=[
                ParsedBlock(layoutTag="section-title", text="2.2 Gaussian Integral"),
                ParsedBlock(
                    layoutTag="paragraph",
                    text=" ".join(["Supporting math context sentence."] * 16),
                ),
                ParsedBlock(layoutTag="equation", text=display_math),
            ],
        ),
    ]

    chunks = chunk_parsed_pages(
        pages=pages,
        chapter_id="test-chapter-1234abcd",
        chapter_title="Algorithms & Integrals",
        max_chunk_chars=600,
        min_chunk_chars=150,
    )

    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.text.count("```") % 2 == 0
        assert chunk.text.count("$$") % 2 == 0
        assert chunk.section != ""
        assert chunk.page >= 1
        assert chunk.pageEnd >= chunk.page

    code_chunks = [c for c in chunks if c.hasCode]
    assert len(code_chunks) == 1
    assert "def step_0(x):" in code_chunks[0].text
    assert "def step_27(x):" in code_chunks[0].text

    math_chunks = [c for c in chunks if c.hasEquation]
    assert any("\\int_0^\\infty" in c.text and "\\frac{\\sqrt{\\pi}}{2}" in c.text for c in math_chunks)


def test_sarvam_doc_ai_multi_batch_and_page_offsets() -> None:
    pdf_22 = _build_blank_pages_pdf(22)
    mock_client = MagicMock()

    job_1 = SimpleNamespace(job_id="job-batch-1")
    job_2 = SimpleNamespace(job_id="job-batch-2")
    mock_client.doc_ai.parse.side_effect = [job_1, job_2]
    mock_client.doc_ai.get_status.side_effect = [
        SimpleNamespace(status="completed"),
        SimpleNamespace(status="completed"),
    ]

    batch1_result = SimpleNamespace(
        documents=[
            SimpleNamespace(
                pages=[
                    SimpleNamespace(
                        page_num=1,
                        blocks=[
                            SimpleNamespace(layout_tag="title", text="Batch 1 Start", reading_order=1),
                            SimpleNamespace(layout_tag="paragraph", text="Content on page one.", reading_order=2),
                        ],
                    ),
                    SimpleNamespace(
                        page_num=20,
                        blocks=[
                            SimpleNamespace(layout_tag="paragraph", text="Content on page twenty.", reading_order=1),
                        ],
                    ),
                ]
            )
        ]
    )
    batch2_result = SimpleNamespace(
        documents=[
            SimpleNamespace(
                pages=[
                    SimpleNamespace(
                        page_num=1,
                        blocks=[
                            SimpleNamespace(layout_tag="section-title", text="Batch 2 Section", reading_order=1),
                            SimpleNamespace(layout_tag="paragraph", text="Content on global page 21.", reading_order=2),
                        ],
                    ),
                    SimpleNamespace(
                        page_num=2,
                        blocks=[
                            SimpleNamespace(layout_tag="paragraph", text="Content on global page 22.", reading_order=1),
                        ],
                    ),
                ]
            )
        ]
    )
    mock_client.doc_ai.get_results.side_effect = [batch1_result, batch2_result]

    ingested = ingest_pdf(
        pdf_bytes=pdf_22,
        filename="nptel_22_pages.pdf",
        prefer_doc_ai=True,
        doc_ai_client=mock_client,
    )

    assert ingested.parserUsed == "sarvam_doc_ai"
    assert ingested.fallbackReason is None
    assert ingested.pageCount == 22
    assert mock_client.doc_ai.parse.call_count == 2

    for call in mock_client.doc_ai.parse.call_args_list:
        kwargs = call.kwargs
        assert isinstance(kwargs["file"], list)
        assert len(kwargs["file"]) == 1
        assert kwargs["language"] == "en-IN"
        assert kwargs["output_format"] == "md"

    all_pages = {chunk.page for chunk in ingested.chunks} | {
        chunk.pageEnd for chunk in ingested.chunks
    }
    assert 21 in all_pages or any("global page 21" in c.text for c in ingested.chunks)
    assert any(c.pageEnd == 22 for c in ingested.chunks)


def test_doc_ai_failure_triggers_automatic_pymupdf_fallback() -> None:
    stem_pdf = _build_3_page_stem_pdf()
    mock_client = MagicMock()
    mock_client.doc_ai.parse.side_effect = RuntimeError("API timeout")

    ingested = ingest_pdf(
        pdf_bytes=stem_pdf,
        filename="stem_fallback.pdf",
        prefer_doc_ai=True,
        doc_ai_client=mock_client,
    )

    assert ingested.parserUsed == "pymupdf_fallback"
    assert ingested.fallbackReason is not None and len(ingested.fallbackReason) > 0
    assert ingested.pageCount == 3
    assert len(ingested.chunks) >= 1
    assert any("F = ma" in c.text for c in ingested.chunks)


def test_deterministic_chunk_ids_and_metadata() -> None:
    stem_pdf = _build_3_page_stem_pdf()

    run_1 = ingest_pdf(
        pdf_bytes=stem_pdf,
        filename="NPTEL Lecture_01.pdf",
        prefer_doc_ai=False,
    )
    run_2 = ingest_pdf(
        pdf_bytes=stem_pdf,
        filename="NPTEL Lecture_01.pdf",
        prefer_doc_ai=False,
    )

    assert run_1.chapterId == run_2.chapterId
    assert [c.chunkId for c in run_1.chunks] == [c.chunkId for c in run_2.chunks]
    for idx, chunk in enumerate(run_1.chunks):
        assert chunk.chunkId == f"{run_1.chapterId}_c{idx:03d}"
        assert len(chunk.section.strip()) > 0
        assert chunk.page >= 1
        assert chunk.pageEnd >= chunk.page
