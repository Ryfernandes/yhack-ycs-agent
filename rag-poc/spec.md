# RAG System Spec

## Purpose

Build a durable RAG pipeline for an agent with grounded knowledge about y/cs, Yale Computer Society, and Yale University more broadly. The system should be easy to update as source documents change, and easy to query from a separate runtime path.

## Current Stack Plan

- Source corpus: markdown files under `rag-context/`
- Exclusions: ignore `.mdx` files, including seed files
- Document representation: LlamaIndex `Document`
- Loader approach: custom markdown file loader over `rag-context/`, while still using LlamaIndex document and chunking primitives
- Chunking: LlamaIndex `MarkdownNodeParser` followed by `SentenceSplitter`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: FAISS
- Persistence: FAISS index stored on disk, plus local metadata/state files for chunk text, embeddings, and document tracking
- Query interface: local Python CLI loop for iterative testing

## Architecture

The system is being split into two operational paths:

1. Vector store update path
   - Scans `rag-context/` for `.md` files only
   - Detects new, modified, or deleted files since the last successful update
   - Chunks and embeds only those changed documents
   - Removes old chunks for modified or deleted documents before writing new ones
   - Saves the updated vector store and metadata to disk

2. Query path
   - Loads the already-persisted FAISS index and chunk metadata from disk
   - Embeds the incoming query
   - Runs similarity search without rebuilding the store
   - Supports an `input()` loop so multiple queries can be tested in one session

## Storage Plan

FAISS can be persisted to disk with `faiss.write_index(...)` and loaded later with `faiss.read_index(...)`, so the vector store does not need to be rebuilt from scratch each time.

Because FAISS only stores vectors and index structure, we also need companion files for:

- chunk text
- chunk metadata
- document-to-chunk mappings
- document modification timestamps
- stored embeddings for unchanged chunks

Planned storage directory:

- `vector_store/faiss.index`
- `vector_store/chunks.json`
- `vector_store/embeddings.npy`
- `vector_store/state.json`

Code layout:

- `rag_shared.py`: shared loader/chunking/search/storage utilities
- `update_vector_store.py`: incremental updater plus full rebuild path
- `query_vector_store.py`: interactive query CLI
- `rag-poc.py`: compatibility dispatcher for the split scripts

## Incremental Update Requirements

- Only `.md` files are indexed
- `.mdx` files are ignored
- New documents are chunked, embedded, and appended
- Modified documents are re-chunked and re-embedded
- Deleted documents are removed during normal incremental updates
- Before adding updated chunks, the old chunks for that document must be removed from the persisted store
- A full rebuild function must exist to wipe and reconstruct the store from the current markdown corpus

## Testing Plan

The project should keep lightweight unit/regression coverage around the update bookkeeping so future refactors do not break persistence behavior.

Current test targets:

- `collect_file_changes(...)`
  - detects new files
  - detects modified files via `mtime_ns`
  - detects deleted files from the saved state
  - ignores `.mdx` files

- `remove_documents_from_store(...)`
  - removes the correct chunk rows
  - keeps chunk and embedding ordering aligned
  - clears removed document entries from the state

- `incremental_update(...)`
  - deletion-only updates persist without forcing `--rebuild`
  - modified documents replace old chunks instead of appending duplicates
  - unchanged documents keep their existing chunks/embeddings

Test location:

- `tests/test_update_vector_store.py`

## Notes For Long-Term Evolution

Potential future upgrades if this outgrows plain FAISS + local files:

- Chroma for easier metadata persistence and local development ergonomics
- LanceDB for a local analytic/vector-store workflow
- Qdrant if filtering, richer retrieval features, or a server-backed deployment becomes useful

For now, persisted FAISS plus explicit metadata/state files is the preferred direction because it keeps the stack lightweight and close to the current PoC.

## Implementation Notes

- Because `IndexFlatIP` is simple and reliable for the current PoC, updates rebuild the persisted FAISS index from the stored chunk embeddings after any add/remove operation.
- That means changed documents are re-embedded, unchanged documents keep their stored embeddings, and the full corpus does not need to be re-embedded on every update.
- Deletions are handled by dropping the deleted document's chunk rows from the persisted chunk/embedding data and rebuilding the FAISS index from what remains.
