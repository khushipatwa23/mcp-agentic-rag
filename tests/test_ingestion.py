from pathlib import Path

import pytest

from agentic_rag.ingestion import (
    chunk_documents,
    chunk_text,
    document_from_web_page,
    iter_source_files,
    load_file,
    parse_markdown_sections,
)
from agentic_rag.models import Document


def test_markdown_split_into_sections_with_stable_ids():
    text = "# Title\n\n## First?\n\nAnswer one.\n\n## Second?\n\nAnswer two.\n"
    docs = parse_markdown_sections(text, source="faq.md", id_prefix="faq")
    assert [d.id for d in docs] == ["faq-01", "faq-02"]
    assert [d.title for d in docs] == ["First?", "Second?"]
    assert docs[0].text == "First?\n\nAnswer one."


def test_preamble_kept_only_when_it_has_content():
    docs = parse_markdown_sections("# Title\n\nIntro text.\n\n## Q\n\nA", "f.md", "f")
    assert docs[0].id == "f-00"
    assert docs[0].text == "Intro text."


def test_headings_inside_code_fences_do_not_split():
    text = "## Real section\n\n```markdown\n## not a heading\n```\n"
    docs = parse_markdown_sections(text, "f.md", "f")
    assert len(docs) == 1
    assert "## not a heading" in docs[0].text


def test_text_file_is_one_document(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("Plain notes.\n\nSecond paragraph.")
    docs = load_file(path, root=tmp_path)
    assert len(docs) == 1
    assert docs[0].source == "notes.txt"


def test_missing_path_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        iter_source_files([tmp_path / "missing"])


def test_short_text_is_a_single_chunk():
    assert chunk_text("short text", chunk_size=100, overlap=10) == ["short text"]
    assert chunk_text("   ", chunk_size=100, overlap=10) == []


def test_long_text_chunks_respect_size_overlap_and_coverage():
    sentences = [f"Sentence number {i} talks about topic {i % 7}." for i in range(120)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=300, overlap=60)

    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    for sentence in sentences:  # nothing is lost
        assert any(sentence in c for c in chunks)
    # consecutive chunks overlap: chunk 2 starts with the last sentence of chunk 1
    last_sentence_of_first = chunks[0].split(". ")[-1]
    assert chunks[1].startswith(last_sentence_of_first.rstrip("."))


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("x" * 500, chunk_size=100, overlap=100)


def test_unbreakable_text_is_hard_split():
    chunks = chunk_text("x" * 250, chunk_size=100, overlap=10)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks).count("x") >= 250


def test_chunk_ids_derive_from_document():
    doc = Document(id="doc-1", text="a " * 400, source="s")
    chunks = chunk_documents([doc], chunk_size=200, overlap=20)
    assert [c.id for c in chunks] == [f"doc-1::{i}" for i in range(len(chunks))]
    assert all(c.doc_id == "doc-1" for c in chunks)


def test_web_page_document_id_is_stable():
    a = document_from_web_page("https://example.com/a", "# Page\n\nBody", title="Page")
    b = document_from_web_page("https://example.com/a", "# Changed", title="Page")
    assert a.id == b.id and a.id.startswith("web-")
    assert a.metadata["origin"] == "web"
