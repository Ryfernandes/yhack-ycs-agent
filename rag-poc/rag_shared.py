from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
CONTEXT_DIR = BASE_DIR / "rag-context"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss.index"
CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.json"
EMBEDDINGS_PATH = VECTOR_STORE_DIR / "embeddings.npy"
STATE_PATH = VECTOR_STORE_DIR / "state.json"

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100
MIN_CHUNK_CHARS = 40


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def iso_date_from_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).date().isoformat()


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).isoformat()


def list_markdown_files(input_dir: Path = CONTEXT_DIR) -> list[Path]:
    return sorted(path.resolve() for path in input_dir.rglob("*.md") if path.is_file())


# Creates a llama_index compatible document object from a markdown file path, with the ability to add some
# custom logic
def build_document(file_path: Path, input_dir: Path = CONTEXT_DIR) -> Document:
    resolved_path = file_path.resolve()
    stat = resolved_path.stat()
    rel_path = resolved_path.relative_to(input_dir.resolve())

    metadata = {
        "file_path": str(resolved_path),
        "file_name": resolved_path.name,
        "file_type": "text/markdown",
        "file_size": stat.st_size,
        "creation_date": iso_date_from_timestamp(stat.st_ctime),
        "last_modified_date": iso_date_from_timestamp(stat.st_mtime),
        "source": str(resolved_path),
        "source_rel_path": str(rel_path), # Rel path may not be needed
    }

    text = resolved_path.read_text(encoding="utf-8")
    return Document(text=text, id_=str(resolved_path), metadata=metadata)


# Creates llama_index documents for all file paths sent in
def load_markdown_documents(file_paths: list[Path], input_dir: Path = CONTEXT_DIR) -> list[Document]:
    return [build_document(file_path, input_dir=input_dir) for file_path in file_paths]


# Does the normal markdown-based chunking step
def chunk_markdown_documents(documents: list[Document]):
    parser = MarkdownNodeParser(
        include_metadata=True,
        include_prev_next_rel=True,
        header_path_separator=" / ",
    )
    return parser.get_nodes_from_documents(documents)

# Splits large node objects into smaller objects
def split_large_nodes(nodes, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.get_nodes_from_documents(nodes)

# Strips whitespace from text safely
def clean_text(text: str) -> str:
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(lines).strip()

# Removes chunks that are too short (likely titles/headings)
def is_too_short(text: str, min_chars: int = MIN_CHUNK_CHARS) -> bool:
    return len(text.strip()) < min_chars

# Takes llama_index nodes and turns them into custom chunk records
def build_chunk_records(final_nodes) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []

    for i, node in enumerate(final_nodes):
        text = clean_text(node.get_content())
        # Step of actually excluding titles
        if is_too_short(text):
            continue

        metadata = dict(node.metadata or {})
        document_id = metadata.get("file_path") or metadata.get("source")

        metadata["chunk_index"] = i # Maybe this won't make the most sense to do? At least since we're not always adding all chunk records
        metadata["llama_node_id"] = node.node_id
        metadata["char_length"] = len(text)
        metadata["document_id"] = document_id
        metadata["filename"] = metadata.get("file_name") or metadata.get("filename")

        records.append(
            ChunkRecord(
                chunk_id=node.node_id,
                text=text,
                metadata=metadata,
            )
        )

    return records


# Loads embedding model from HF
def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)

# Creates a placeholder with the right number of parameters for embeddings, but no chunks yet
def empty_embeddings(dimension: int) -> np.ndarray:
    return np.empty((0, dimension), dtype="float32")

# Encodes all of the chunks
def embed_chunks(model: SentenceTransformer, chunks: list[ChunkRecord]) -> np.ndarray:
    if not chunks:
        return empty_embeddings(model.get_sentence_embedding_dimension())

    embeddings = model.encode(
        [chunk.text for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(embeddings, dtype="float32")

# Creates the faiss index
def build_faiss_index(embeddings: np.ndarray, dimension: int) -> faiss.Index:
    index = faiss.IndexFlatIP(dimension)
    if embeddings.size:
        index.add(embeddings)
    return index

# Runs a search on the passed in faiss index and gets the data from the chunks list to pass back
def search(
    query: str,
    model: SentenceTransformer,
    index: faiss.Index,
    chunks: list[ChunkRecord],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if not chunks or index.ntotal == 0:
        return []

    query_embedding = model.encode([query], normalize_embeddings=True)
    query_embedding = np.asarray(query_embedding, dtype="float32")

    k = min(top_k, len(chunks))
    scores, indices = index.search(query_embedding, k)

    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = chunks[idx] # What is indices[0], and how are chunks/indices being reliably connected together?
        results.append(
            {
                "score": float(score),
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
        )

    return results

# Aggregate statistics about chunks
def print_chunk_stats(chunks: list[ChunkRecord]) -> None:
    lengths = [len(chunk.text) for chunk in chunks]
    if not lengths:
        print("No chunks found.")
        return

    print(f"Chunks: {len(lengths)}")
    print(f"Min chars: {min(lengths)}")
    print(f"Max chars: {max(lengths)}")
    print(f"Avg chars: {sum(lengths) / len(lengths):.1f}")


# Show the results of running RAG
def preview_results(results: list[dict[str, Any]]) -> None:
    if not results:
        print("No results found.")
        return

    for i, result in enumerate(results, start=1):
        metadata = result["metadata"]
        print("\n" + "=" * 100)
        print(f"Result {i} | score={result['score']:.4f}")
        print("Source:", metadata.get("source"))
        print("Filename:", metadata.get("filename"))
        print("Header path:", metadata.get("header_path"))
        print("Preview:")
        print(result["text"][:800])


# Shows a certain number or nodes from a list passed in
def preview_nodes(nodes, limit: int = 10) -> None:
    for i, node in enumerate(nodes[:limit], start=1):
        print(f"\n=== Node {i} ===")
        print(f"id: {node.node_id}")
        print(f"metadata: {node.metadata}")
        print("text:")
        print(node.get_content()[:800])
        print("-" * 80)


# Returns a dictionary where document id's in the chunk metadata are the keys, and the values are a list of chunk records
def group_chunk_ids_by_document(chunks: list[ChunkRecord]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        document_id = chunk.metadata.get("document_id")
        if document_id:
            grouped[document_id].append(chunk.chunk_id) # How is the chunk_id generated again?
    return dict(grouped)

# Gives the default state for the RAG pipeline to run on 
def default_state(
    model_name: str = DEFAULT_MODEL_NAME,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_dimension: int | None = None,
) -> dict[str, Any]:
    return {
        "version": 1,
        "model_name": model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_dimension": embedding_dimension,
        "last_successful_update_utc": None,
        "documents": {},
    }

# Makes sure the vector store directory exists
def ensure_vector_store_dir() -> None:
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# Load the state from the state path and return the default state if it doesn't exist
def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return default_state()
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))

# Saves the state as JSON to the state path
def save_state(state: dict[str, Any]) -> None:
    ensure_vector_store_dir()
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

# Loads existing chunks from the chunk store JSON as chunk records
def load_chunks() -> list[ChunkRecord]:
    if not CHUNKS_PATH.exists():
        return []

    raw_chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return [ChunkRecord(**raw_chunk) for raw_chunk in raw_chunks]

# Saves chunks to the chunk store JSON
def save_chunks(chunks: list[ChunkRecord]) -> None:
    ensure_vector_store_dir()
    serialized = [asdict(chunk) for chunk in chunks]
    CHUNKS_PATH.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

# Loads embeddings from the np file (or blank if they don't exist)
def load_embeddings(expected_dimension: int | None = None) -> np.ndarray:
    if not EMBEDDINGS_PATH.exists():
        if expected_dimension is None:
            return np.empty((0, 0), dtype="float32")
        return empty_embeddings(expected_dimension)

    embeddings = np.load(EMBEDDINGS_PATH)
    return np.asarray(embeddings, dtype="float32")

# Saves embeddings to the local np file
def save_embeddings(embeddings: np.ndarray) -> None:
    ensure_vector_store_dir()
    np.save(EMBEDDINGS_PATH, embeddings) # Why do we need to save both embeddings and the faiss file?

# Saves the faiss index to a faiss file
def save_faiss_index(embeddings: np.ndarray, dimension: int) -> faiss.Index:
    ensure_vector_store_dir()
    index = build_faiss_index(embeddings, dimension=dimension)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    return index

# Loads the faiss index from a faiss file
def load_faiss_index() -> faiss.Index:
    return faiss.read_index(str(FAISS_INDEX_PATH))

# Saves all of the parts of the vector store, with appropriate validation before save
def save_vector_store(
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
    state: dict[str, Any],
) -> faiss.Index:
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding counts do not match.")

    dimension = int(state.get("embedding_dimension") or 0)
    if embeddings.shape[0] > 0:
        dimension = int(embeddings.shape[1])
    elif dimension <= 0:
        raise ValueError("Embedding dimension is required to persist an empty store.")

    state["embedding_dimension"] = dimension

    save_chunks(chunks)
    save_embeddings(embeddings)
    save_state(state)
    return save_faiss_index(embeddings, dimension=dimension)


# Loads the vector store from a local directory with appropriate validation
def load_vector_store() -> tuple[list[ChunkRecord], np.ndarray, dict[str, Any], faiss.Index | None]:
    state = load_state()
    dimension = state.get("embedding_dimension")
    chunks = load_chunks()
    embeddings = load_embeddings(expected_dimension=dimension)

    if chunks and len(chunks) != len(embeddings):
        raise ValueError("Persisted chunks and embeddings are out of sync.")

    index = load_faiss_index() if FAISS_INDEX_PATH.exists() else None
    return chunks, embeddings, state, index

# Where are documents added to the state?