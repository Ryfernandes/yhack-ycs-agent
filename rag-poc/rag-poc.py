from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from llama_index.core import Document
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from sentence_transformers import SentenceTransformer

# Data Model for chunks

@dataclass
class ChunkRecord:
  chunk_id: str
  text: str
  metadata: dict[str, Any]

# Loading documents

# Using SimpleDirectoryReader for now, not a custom directory reader with rglob
# Just using .mdx to exclude the seed.md's, can also just delete them to reduce complexity

def load_markdown_documents(input_dir: str):
  """
  Load .md files from a directory into LlamaIndex Document objects.
  """
  reader = SimpleDirectoryReader(
    input_dir=input_dir,
    required_exts=[".md"], # Required file extensions to be read by the reader
    recursive=True, # Reads documents in sub-directories, in addition to documents in the top-level directory
    filename_as_id=True, # Good for using the refresh() funciton and updating the index with only new or modified files
  )
  return reader.load_data()

# Chunking documents

# Part 1 = split by markdown structure (headings, etc)
def chunk_markdown_documents(documents):
  """
  Chunk markdown Documents into Nodes using MarkdownNodeParser
  """
  parser = MarkdownNodeParser(
    include_metadata=True, # What does this actually do?
    include_prev_next_rel=True, 
    header_path_separator=" / ", # Why is this important?
  )
  nodes = parser.get_nodes_from_documents(documents)
  return nodes

# Part 2 = take large markdown chunks and break them down
def split_large_nodes(nodes, chunk_size: int = 800, chunk_overlap: int = 100):
  splitter = SentenceSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
  )
  return splitter.get_nodes_from_documents(nodes)

# Post-processing

# Basic newline-based cleanup of text for now
def clean_text(text: str) -> str:
  lines = [line.rstrip() for line in text.splitlines()]
  return "\n".join(lines).strip()

# Drop chunks that don't have enough text in them (headings)
def is_too_short(text: str, min_chars: int = 40) -> bool:
  return len(text.strip()) < min_chars

def build_chunk_records(final_nodes) -> list[ChunkRecord]:
  records: list[ChunkRecord] = []

  for i, node in enumerate(final_nodes):
    text = clean_text(node.get_content())
    if is_too_short(text):
      continue
    metadata = dict(node.metadata or {})
    metadata["chunk_index"] = i
    metadata["llama_node_id"] = node.node_id
    metadata["char_length"] = len(text)

    records.append(
      ChunkRecord(
        chunk_id=node.node_id,
        text=text,
        metadata=metadata,
      )
    )

  return records

# Create vector embeddings from records

def embed_chunks(
    chunks: list[ChunkRecord],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> tuple[SentenceTransformer, np.ndarray]:
  model = SentenceTransformer(model_name)
  texts = [chunk.text for chunk in chunks]

  embeddings = model.encode(
    texts,
    normalize_embeddings = True,
    show_progress_bar = True,
  )

  return model, np.asarray(embeddings, dtype="float32") # Are the embeddings just float values or vectors?

# Populate the vector index

def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
  dimension = embeddings.shape[1]
  index = faiss.IndexFlatIP(dimension) # What alternatives are there to this?
  index.add(embeddings)
  return index

# Run vector search on the vector index

def search(
    query: str,
    model: SentenceTransformer,
    index: faiss.Index,
    chunks: list[ChunkRecord],
    top_k: int = 5,
) -> list[dict[str, Any]]:
  query_embedding = model.encode(
    [query],
    normalize_embeddings=True
  )
  query_embedding = np.asarray(query_embedding, dtype="float32")

  scores, indices = index.search(query_embedding, top_k)

  results: list[dict[str, Any]] = []
  for score, idx in zip(scores[0], indices[0]):
    if idx == -1:
      continue

    chunk = chunks[idx]
    results.append(
      {
        "score": float(score),
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "metadata": chunk.metadata,
      }
    )
  
  return results

# Utility functions for printing
def print_chunk_stats(chunks: list[ChunkRecord]) -> None:
    lengths = [len(chunk.text) for chunk in chunks]
    if not lengths:
        print("No chunks found.")
        return

    print(f"Chunks: {len(lengths)}")
    print(f"Min chars: {min(lengths)}")
    print(f"Max chars: {max(lengths)}")
    print(f"Avg chars: {sum(lengths) / len(lengths):.1f}")


def preview_results(results: list[dict[str, Any]]) -> None:
    for i, result in enumerate(results, start=1):
        metadata = result["metadata"]
        print("\n" + "=" * 100)
        print(f"Result {i} | score={result['score']:.4f}")
        print("Source:", metadata.get("source"))
        print("Filename:", metadata.get("filename"))
        print("Header path:", metadata.get("header_path"))
        print("Preview:")
        print(result["text"][:800])

def preview_nodes(nodes, limit: int = 10):
  """
  Print a small preview of the produced chunks.
  """
  for i, node in enumerate(nodes[:limit], start=1):
    print(f"\n=== Node {i} ===")
    print(f"id: {node.node_id}")
    print(f"metadata: {node.metadata}")
    print("text:")
    print(node.get_content()[:800])
    print("-" * 80)

if __name__ == "__main__":
  input_dir = "./rag-context"
  
  documents = load_markdown_documents(input_dir)
  print(f"Loaded {len(documents)} markdown documents")

  nodes = chunk_markdown_documents(documents)
  print(f"Created {len(nodes)} markdown chunks")

  final_nodes = split_large_nodes(
    nodes,
    chunk_size=800,
    chunk_overlap=100
  )
  print(f"Final nodes after sentence splitting: {len(final_nodes)}")

  chunks = build_chunk_records(final_nodes)
  print_chunk_stats(chunks)

  model, embeddings = embed_chunks(chunks)
  print("Embeddings shape:", embeddings.shape)

  index = build_faiss_index(embeddings)
  print("FAISS vectors indexed:", index.ntotal)

  query = "I'm planning an event for the end-of-year gala. What qualifies as a large event?"
  results = search(query, model, index, chunks, top_k=5)

  preview_results(results)

  #preview_nodes(nodes)
  