"""Unit tests for langchain_integration.rag._load_one dispatch + metadata."""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document

from langchain_integration import rag


def _stub_doc(text: str = "hello world"):
    return [Document(page_content=text, metadata={})]


def test_load_one_dispatches_url_to_web_loader():
    with patch.object(rag, "WebBaseLoader") as mock:
        mock.return_value.load.return_value = _stub_doc()
        rag._load_one("https://example.com/page")
        mock.assert_called_once_with("https://example.com/page")


def test_load_one_dispatches_pdf_to_pypdf_loader():
    with patch("langchain_community.document_loaders.PyPDFLoader") as mock:
        mock.return_value.load.return_value = _stub_doc()
        rag._load_one("/tmp/sample.pdf")
        mock.assert_called_once_with("/tmp/sample.pdf")


@pytest.mark.parametrize("ext", [".md", ".markdown", ".txt", ".rst"])
def test_load_one_dispatches_text_extensions_to_text_loader(ext, tmp_path):
    path = tmp_path / f"doc{ext}"
    path.write_text("plain content")
    with patch.object(rag, "TextLoader") as mock:
        mock.return_value.load.return_value = _stub_doc()
        rag._load_one(str(path))
        mock.assert_called_once_with(str(path), encoding="utf-8")


def test_load_one_unknown_extension_falls_back_to_text_loader(tmp_path):
    path = tmp_path / "doc.unknown-ext"
    path.write_text("plain content")
    with patch.object(rag, "TextLoader") as mock:
        mock.return_value.load.return_value = _stub_doc()
        rag._load_one(str(path))
        mock.assert_called_once_with(str(path), encoding="utf-8")


def test_build_kb_from_files_propagates_source_and_chunk_index(tmp_path):
    md = tmp_path / "guide.md"
    md.write_text("para one. " * 200)  # long enough to chunk

    vs = rag.build_kb_from_files([str(md)], chunk_size=200, chunk_overlap=20)
    assert len(vs.db) > 1
    seen_chunk_indices = set()
    for doc_id, meta in vs.db.metadata.items():
        assert meta["source"] == str(md)
        assert "chunk_index" in meta
        seen_chunk_indices.add(meta["chunk_index"])
    # multiple chunks → multiple indices
    assert seen_chunk_indices == set(range(len(seen_chunk_indices)))
