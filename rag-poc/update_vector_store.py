from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rag_shared import (
    CONTEXT_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MODEL_NAME,
    ChunkRecord,
    build_chunk_records,
    chunk_markdown_documents,
    default_state,
    embed_chunks,
    empty_embeddings,
    group_chunk_ids_by_document,
    list_markdown_files,
    load_embedding_model,
    load_markdown_documents,
    load_vector_store,
    print_chunk_stats,
    save_vector_store,
    split_large_nodes,
    utc_now_iso,
)

# Returns markdown files that are new/modified, plus state entries whose files were deleted.
def collect_file_changes(state: dict, input_dir: Path = CONTEXT_DIR) -> tuple[list[Path], list[str]]:
    changed_files: list[Path] = []
    known_documents = state.get("documents", {})
    current_files = list_markdown_files(input_dir)
    current_file_ids = {str(file_path) for file_path in current_files}

    for file_path in current_files:
        stored = known_documents.get(str(file_path))
        current_mtime_ns = file_path.stat().st_mtime_ns
        if not stored or current_mtime_ns > int(stored["mtime_ns"]):
            changed_files.append(file_path)

    deleted_documents = sorted(
        document_id
        for document_id in known_documents
        if document_id not in current_file_ids
    )

    return changed_files, deleted_documents

# FAISS is rebuilt from the kept embedding rows after removals, so the index stays in sync.
def remove_documents_from_store(
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
    document_ids: list[str],
    dimension: int,
    state: dict,
) -> tuple[list[ChunkRecord], np.ndarray]:
    if not document_ids:
        if embeddings.size:
            return chunks, embeddings
        return chunks, empty_embeddings(dimension)

    chunk_ids_to_remove: set[str] = set()
    for document_id in document_ids:
        stored = state.get("documents", {}).get(document_id, {})
        chunk_ids_to_remove.update(stored.get("chunk_ids", []))

    keep_positions = [
        index
        for index, chunk in enumerate(chunks)
        if chunk.chunk_id not in chunk_ids_to_remove
    ]

    kept_chunks = [chunks[index] for index in keep_positions]
    if not keep_positions:
        kept_embeddings = empty_embeddings(dimension)
    else:
        kept_embeddings = np.asarray(embeddings[keep_positions], dtype="float32")

    for document_id in document_ids:
        state.get("documents", {}).pop(document_id, None)

    return kept_chunks, kept_embeddings

def process_documents(file_paths: list[Path], chunk_size: int, chunk_overlap: int) -> list[ChunkRecord]:
    documents = load_markdown_documents(file_paths)
    print(f"Loaded {len(documents)} markdown documents")

    nodes = chunk_markdown_documents(documents)
    print(f"Created {len(nodes)} markdown chunks")

    final_nodes = split_large_nodes(
        nodes,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    print(f"Final nodes after sentence splitting: {len(final_nodes)}")

    chunks = build_chunk_records(final_nodes)
    print_chunk_stats(chunks)
    return chunks

def build_document_state_entries(file_paths: list[Path], chunk_groups: dict[str, list[str]], input_dir: Path) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for file_path in file_paths:
        resolved = file_path.resolve()
        entries[str(resolved)] = {
            "mtime_ns": resolved.stat().st_mtime_ns,
            "source_rel_path": str(resolved.relative_to(input_dir.resolve())),
            "chunk_ids": chunk_groups.get(str(resolved), []),
        }
    return entries

def full_rebuild(input_dir: Path = CONTEXT_DIR, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> None:
    print(f"Running full rebuild from {input_dir}")
    file_paths = list_markdown_files(input_dir)

    state = default_state(
        model_name=DEFAULT_MODEL_NAME,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    model = load_embedding_model(state["model_name"])
    state["embedding_dimension"] = model.get_sentence_embedding_dimension()

    chunks = process_documents(file_paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embed_chunks(model, chunks)

    state["documents"] = build_document_state_entries(
        file_paths,
        group_chunk_ids_by_document(chunks),
        input_dir=input_dir,
    )
    state["last_successful_update_utc"] = utc_now_iso()

    index = save_vector_store(chunks, embeddings, state)
    print(f"Saved FAISS vectors: {index.ntotal}")
    print("Full rebuild complete.")

def incremental_update(input_dir: Path = CONTEXT_DIR) -> None:
    chunks, embeddings, state, _ = load_vector_store()

    model_name = state.get("model_name") or DEFAULT_MODEL_NAME
    chunk_size = int(state.get("chunk_size") or DEFAULT_CHUNK_SIZE)
    chunk_overlap = int(state.get("chunk_overlap") or DEFAULT_CHUNK_OVERLAP)

    model = load_embedding_model(model_name)
    dimension = model.get_sentence_embedding_dimension()
    state["model_name"] = model_name
    state["chunk_size"] = chunk_size
    state["chunk_overlap"] = chunk_overlap
    state["embedding_dimension"] = dimension
    state.setdefault("documents", {})

    if embeddings.size == 0:
        embeddings = empty_embeddings(dimension)

    changed_files, deleted_document_ids = collect_file_changes(state, input_dir=input_dir)
    if not changed_files and not deleted_document_ids:
        print("No new, modified, or deleted markdown files found.")
        return

    if changed_files:
        print(f"Found {len(changed_files)} new or modified markdown files:")
        for file_path in changed_files:
            print(f"  - {file_path}")

    if deleted_document_ids:
        print(f"Found {len(deleted_document_ids)} deleted markdown files:")
        for document_id in deleted_document_ids:
            print(f"  - {document_id}")

    changed_ids = [str(file_path.resolve()) for file_path in changed_files]
    chunks, embeddings = remove_documents_from_store(
        chunks,
        embeddings,
        changed_ids + deleted_document_ids,
        dimension=dimension,
        state=state,
    )

    if changed_files:
        new_chunks = process_documents(changed_files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        new_embeddings = embed_chunks(model, new_chunks)

        chunks.extend(new_chunks)
        if embeddings.size == 0:
            embeddings = new_embeddings
        elif new_embeddings.size != 0:
            embeddings = np.vstack([embeddings, new_embeddings]).astype("float32")

        state["documents"].update(
            build_document_state_entries(
                changed_files,
                group_chunk_ids_by_document(new_chunks),
                input_dir=input_dir,
            )
        )

    state["last_successful_update_utc"] = utc_now_iso()

    index = save_vector_store(chunks, embeddings, state)
    print(f"Saved FAISS vectors: {index.ntotal}")
    print("Incremental update complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update the persisted RAG vector store.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe the current store and rebuild from all markdown files in rag-context.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rebuild:
        full_rebuild()
        return

    incremental_update()


if __name__ == "__main__":
    main()
