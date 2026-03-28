# State Object Notes

## What it is

The state object is the small JSON-backed control record for the persisted RAG system. It is stored at `vector_store/state.json`.

Its job is not to hold the actual chunk text or the FAISS vectors. Instead, it keeps the metadata the updater needs in order to decide:

- which embedding model the store was built with
- which chunking settings were used
- what embedding dimension the vectors have
- when the last successful update happened
- which source documents have already been indexed
- what chunks belong to each indexed document

## Why it exists

FAISS is good at storing vectors and running similarity search, but it does not by itself manage all of the bookkeeping needed for incremental document updates.

The state object fills that gap. It lets the updater compare the current markdown files on disk against the last known indexed version, so we only process files that are new, modified, or deleted.

## Shape

The state object is created in [`rag_shared.py`](/Users/ryan/Documents/code/yhack-2026/yhack-ycs-agent/rag-poc/rag_shared.py) by `default_state(...)`, and it looks like this conceptually:

```json
{
  "version": 1,
  "model_name": "sentence-transformers/all-MiniLM-L6-v2",
  "chunk_size": 800,
  "chunk_overlap": 100,
  "embedding_dimension": 384,
  "last_successful_update_utc": "2026-03-28T12:34:56.000000+00:00",
  "documents": {
    "/absolute/path/to/file.md": {
      "mtime_ns": 1710000000000000000,
      "source_rel_path": "general-yale/academics-and-research.md",
      "chunk_ids": [
        "chunk-id-1",
        "chunk-id-2"
      ]
    }
  }
}
```

## Field-by-field purpose

- `version`
  - A simple schema version for the state file.

- `model_name`
  - The embedding model used to create the stored vectors.
  - This matters because queries must use the same embedding space as the indexed chunks.

- `chunk_size`
  - The `SentenceSplitter` chunk size used when building the current store.

- `chunk_overlap`
  - The `SentenceSplitter` overlap used when building the current store.

- `embedding_dimension`
  - The width of each embedding vector.
  - For `all-MiniLM-L6-v2`, this is typically `384`.

- `last_successful_update_utc`
  - Timestamp for the last completed update or rebuild.
  - Mostly useful for debugging and visibility.

- `documents`
  - A mapping from document path to document-specific indexing metadata.

## Document entry purpose

Each entry inside `documents` represents one indexed markdown file.

For each document we store:

- `mtime_ns`
  - The file's modification time in nanoseconds when it was last indexed.
  - On the next run, the updater compares the file's current `st_mtime_ns` to this value.
  - If the current value is newer, the file is considered changed and must be reprocessed.

- `source_rel_path`
  - The file path relative to `rag-context/`.
  - This is mainly for readability and debugging.

- `chunk_ids`
  - The IDs of the chunks currently associated with that document.
  - This is what allows the updater to remove the old chunks for a modified document before adding its new chunks.

## How incremental update uses it

The update flow works roughly like this:

1. Load `state.json`, `chunks.json`, and `embeddings.npy`.
2. Scan `rag-context/` for `.md` files.
3. For each file, compare its current `st_mtime_ns` with the stored `documents[file]["mtime_ns"]`.
4. If the file is new or newer than the stored timestamp, mark it as changed.
5. If a file path exists in `state.json` but no longer exists on disk, mark it as deleted.
6. For changed files:
   - remove the old chunk rows tied to that document
   - re-chunk and re-embed the current file contents
   - append the new chunks and embeddings
7. For deleted files:
   - remove their old chunk rows
   - remove their document entries from `state.json`
8. Rewrite the persisted files and update the document entries in `state.json`.

## How it relates to the other persisted files

The persisted store is split across several files:

- `vector_store/faiss.index`
  - The FAISS similarity index

- `vector_store/chunks.json`
  - The chunk text and chunk metadata

- `vector_store/embeddings.npy`
  - The raw embedding matrix, one row per chunk

- `vector_store/state.json`
  - The control metadata that ties documents to chunk IDs and tracks update state

You can think of the state object as the coordinator:

- FAISS answers "which vectors are similar?"
- `chunks.json` answers "what text/metadata does row N correspond to?"
- `embeddings.npy` answers "what are the stored vectors?"
- `state.json` answers "which documents were indexed, and which chunk rows came from them?"

## Why we store `chunk_ids`

When a file changes, the chunk boundaries may also change. That means we cannot safely update the store by only appending new chunks. We first need to remove the previous chunks that came from that file.

The `chunk_ids` list gives us a reliable way to identify which stored chunks belong to that document, so they can be dropped before the new version is added.

## Deletion handling

If a markdown file disappears from `rag-context/`, the updater now treats that as a normal incremental change:

- the deleted document is found from the saved `documents` mapping
- its old `chunk_ids` are removed from the stored chunk/embedding data
- its state entry is removed from `state.json`
- the FAISS index is rebuilt from the remaining embeddings

Full rebuild is still useful as a clean reset path, but deletions no longer require it.
