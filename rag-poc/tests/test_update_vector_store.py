from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_shared import ChunkRecord
import update_vector_store as updater


class FakeModel:
    def __init__(self, dimension: int) -> None:
        self._dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension


def test_collect_file_changes_detects_new_modified_deleted_and_ignores_mdx(tmp_path: Path) -> None:
    input_dir = tmp_path / "rag-context"
    input_dir.mkdir()

    kept_file = input_dir / "kept.md"
    updated_file = input_dir / "updated.md"
    new_file = input_dir / "new.md"
    ignored_file = input_dir / "seed.mdx"

    kept_file.write_text("kept", encoding="utf-8")
    updated_file.write_text("updated", encoding="utf-8")
    new_file.write_text("new", encoding="utf-8")
    ignored_file.write_text("ignore me", encoding="utf-8")

    deleted_file = input_dir / "deleted.md"

    state = {
        "documents": {
            str(kept_file.resolve()): {
                "mtime_ns": kept_file.stat().st_mtime_ns,
                "source_rel_path": "kept.md",
                "chunk_ids": ["kept-1"],
            },
            str(updated_file.resolve()): {
                "mtime_ns": updated_file.stat().st_mtime_ns - 1,
                "source_rel_path": "updated.md",
                "chunk_ids": ["updated-1"],
            },
            str(deleted_file.resolve()): {
                "mtime_ns": 1,
                "source_rel_path": "deleted.md",
                "chunk_ids": ["deleted-1"],
            },
        }
    }

    changed_files, deleted_documents = updater.collect_file_changes(state, input_dir=input_dir)

    assert [file_path.name for file_path in changed_files] == ["new.md", "updated.md"]
    assert deleted_documents == [str(deleted_file.resolve())]


def test_remove_documents_from_store_keeps_chunk_embedding_alignment() -> None:
    state = {
        "documents": {
            "doc-1": {"chunk_ids": ["chunk-1", "chunk-2"]},
            "doc-2": {"chunk_ids": ["chunk-3"]},
        }
    }
    chunks = [
        ChunkRecord("chunk-1", "one", {"document_id": "doc-1"}),
        ChunkRecord("chunk-2", "two", {"document_id": "doc-1"}),
        ChunkRecord("chunk-3", "three", {"document_id": "doc-2"}),
    ]
    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
        ],
        dtype="float32",
    )

    kept_chunks, kept_embeddings = updater.remove_documents_from_store(
        chunks=chunks,
        embeddings=embeddings,
        document_ids=["doc-1"],
        dimension=2,
        state=state,
    )

    assert [chunk.chunk_id for chunk in kept_chunks] == ["chunk-3"]
    assert kept_embeddings.tolist() == [[3.0, 0.0]]
    assert "doc-1" not in state["documents"]
    assert "doc-2" in state["documents"]


def test_incremental_update_persists_deletion_without_rebuild(monkeypatch, tmp_path: Path) -> None:
    input_dir = tmp_path / "rag-context"
    input_dir.mkdir()
    kept_file = input_dir / "kept.md"
    kept_file.write_text("keep me", encoding="utf-8")

    kept_id = str(kept_file.resolve())
    deleted_id = str((input_dir / "deleted.md").resolve())
    state = {
        "model_name": "fake-model",
        "chunk_size": 800,
        "chunk_overlap": 100,
        "documents": {
            kept_id: {
                "mtime_ns": kept_file.stat().st_mtime_ns,
                "source_rel_path": "kept.md",
                "chunk_ids": ["keep-1"],
            },
            deleted_id: {
                "mtime_ns": 1,
                "source_rel_path": "deleted.md",
                "chunk_ids": ["gone-1"],
            },
        },
    }
    chunks = [
        ChunkRecord("keep-1", "keep", {"document_id": kept_id}),
        ChunkRecord("gone-1", "gone", {"document_id": deleted_id}),
    ]
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype="float32",
    )

    monkeypatch.setattr(
        updater,
        "load_vector_store",
        lambda: (deepcopy(chunks), embeddings.copy(), deepcopy(state), None),
    )
    monkeypatch.setattr(updater, "load_embedding_model", lambda _: FakeModel(3))

    def fail_process_documents(*args, **kwargs):
        raise AssertionError("Deletion-only update should not reprocess documents.")

    monkeypatch.setattr(updater, "process_documents", fail_process_documents)

    saved: dict[str, object] = {}

    def fake_save_vector_store(saved_chunks, saved_embeddings, saved_state):
        saved["chunks"] = deepcopy(saved_chunks)
        saved["embeddings"] = np.asarray(saved_embeddings, dtype="float32")
        saved["state"] = deepcopy(saved_state)

        class DummyIndex:
            ntotal = len(saved_chunks)

        return DummyIndex()

    monkeypatch.setattr(updater, "save_vector_store", fake_save_vector_store)

    updater.incremental_update(input_dir=input_dir)

    saved_chunks = saved["chunks"]
    saved_embeddings = saved["embeddings"]
    saved_state = saved["state"]

    assert [chunk.chunk_id for chunk in saved_chunks] == ["keep-1"]
    assert saved_embeddings.tolist() == [[1.0, 0.0, 0.0]]
    assert deleted_id not in saved_state["documents"]
    assert kept_id in saved_state["documents"]
    assert saved_state["last_successful_update_utc"] is not None


def test_incremental_update_replaces_modified_document_chunks(monkeypatch, tmp_path: Path) -> None:
    input_dir = tmp_path / "rag-context"
    input_dir.mkdir()

    changed_file = input_dir / "changed.md"
    unchanged_file = input_dir / "unchanged.md"
    changed_file.write_text("new content", encoding="utf-8")
    unchanged_file.write_text("still here", encoding="utf-8")

    changed_id = str(changed_file.resolve())
    unchanged_id = str(unchanged_file.resolve())
    state = {
        "model_name": "fake-model",
        "chunk_size": 800,
        "chunk_overlap": 100,
        "documents": {
            changed_id: {
                "mtime_ns": changed_file.stat().st_mtime_ns - 1,
                "source_rel_path": "changed.md",
                "chunk_ids": ["old-changed-1"],
            },
            unchanged_id: {
                "mtime_ns": unchanged_file.stat().st_mtime_ns,
                "source_rel_path": "unchanged.md",
                "chunk_ids": ["steady-1"],
            },
        },
    }
    chunks = [
        ChunkRecord("old-changed-1", "old changed", {"document_id": changed_id}),
        ChunkRecord("steady-1", "steady", {"document_id": unchanged_id}),
    ]
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype="float32",
    )
    new_chunks = [
        ChunkRecord("new-changed-1", "new changed", {"document_id": changed_id}),
        ChunkRecord("new-changed-2", "new changed second", {"document_id": changed_id}),
    ]
    new_embeddings = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.5, 0.5],
        ],
        dtype="float32",
    )

    monkeypatch.setattr(
        updater,
        "load_vector_store",
        lambda: (deepcopy(chunks), embeddings.copy(), deepcopy(state), None),
    )
    monkeypatch.setattr(updater, "load_embedding_model", lambda _: FakeModel(3))
    monkeypatch.setattr(
        updater,
        "process_documents",
        lambda file_paths, chunk_size, chunk_overlap: deepcopy(new_chunks),
    )
    monkeypatch.setattr(updater, "embed_chunks", lambda model, chunks: new_embeddings.copy())

    saved: dict[str, object] = {}

    def fake_save_vector_store(saved_chunks, saved_embeddings, saved_state):
        saved["chunks"] = deepcopy(saved_chunks)
        saved["embeddings"] = np.asarray(saved_embeddings, dtype="float32")
        saved["state"] = deepcopy(saved_state)

        class DummyIndex:
            ntotal = len(saved_chunks)

        return DummyIndex()

    monkeypatch.setattr(updater, "save_vector_store", fake_save_vector_store)

    updater.incremental_update(input_dir=input_dir)

    saved_chunks = saved["chunks"]
    saved_embeddings = saved["embeddings"]
    saved_state = saved["state"]

    assert [chunk.chunk_id for chunk in saved_chunks] == [
        "steady-1",
        "new-changed-1",
        "new-changed-2",
    ]
    assert saved_embeddings.tolist() == [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.5, 0.5],
    ]
    assert saved_state["documents"][changed_id]["chunk_ids"] == [
        "new-changed-1",
        "new-changed-2",
    ]
    assert saved_state["documents"][unchanged_id]["chunk_ids"] == ["steady-1"]
