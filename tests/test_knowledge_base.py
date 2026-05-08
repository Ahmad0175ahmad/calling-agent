import pytest
import uuid
from unittest.mock import patch, MagicMock

from app.modules.knowledge_base import KnowledgeBase


@pytest.fixture
def kb_local(tmp_path, mock_settings):
    # Mock ChromaDB client + collection
    with patch("app.modules.knowledge_base.chromadb.PersistentClient") as mock_client:
        mock_collection = MagicMock()
        mock_client.return_value.get_or_create_collection.return_value = mock_collection

        # Force local embedding mode
        with patch("app.modules.knowledge_base.settings") as ms:
            ms.GEMINI_API_KEY = ""

            with patch("app.modules.knowledge_base.SentenceTransformer") as mock_st:
                mock_model = MagicMock()
                mock_model.encode.return_value = [0.1] * 384
                mock_st.return_value = mock_model

                kb = KnowledgeBase(persist_dir=str(tmp_path / "chroma"))
                kb._col = mock_collection  # ensure mocked collection is used
                yield kb


# M6-TC-01
def test_add_document_returns_uuid(kb_local):
    doc_id = kb_local.add_document("Test document", {"language": "en"})
    uuid.UUID(doc_id)  # should not raise


# M6-TC-02
def test_add_document_local_embedding_called(kb_local):
    with patch.object(kb_local._local_model, "encode", wraps=kb_local._local_model.encode) as mock_encode:
        doc_id = kb_local.add_document("Test document", {"language": "en"})

        assert isinstance(doc_id, str)
        mock_encode.assert_called_once()


# M6-TC-03
def test_search_empty_returns_empty(kb_local):
    kb_local._col.query.return_value = {
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    results = kb_local.search("anything", "en")

    assert results == []


# M6-TC-04
def test_search_returns_correct_structure(kb_local):
    kb_local._col.query.return_value = {
        "documents": [["doc1", "doc2"]],
        "metadatas": [[{"language": "en"}, {"language": "en"}]],
        "distances": [[0.1, 0.2]],
    }

    results = kb_local.search("query", "en")

    assert len(results) == 2
    assert results[0]["text"] == "doc1"
    assert results[0]["distance"] == 0.1
    assert results[0]["metadata"] == {"language": "en"}


# M6-TC-05
def test_search_language_filter(kb_local):
    kb_local._col.query.return_value = {
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    kb_local.search("query", "ur")

    _, kwargs = kb_local._col.query.call_args
    assert kwargs["where"] == {"language": "ur"}


# M6-TC-06
def test_search_no_language_filter(kb_local):
    kb_local._col.query.return_value = {
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    kb_local.search("query", language=None)

    _, kwargs = kb_local._col.query.call_args
    assert kwargs["where"] is None


# M6-TC-07
def test_embed_called_once(kb_local):
    with patch.object(kb_local, "_embed", wraps=kb_local._embed) as mock_embed:
        kb_local.add_document("text", {"language": "en"})
        mock_embed.assert_called_once_with("text")


# M6-TC-08
def test_kb_instantiation_local_mode(kb_local):
    assert kb_local is not None