from __future__ import annotations

import argparse

from rag_shared import (
    load_embedding_model,
    load_vector_store,
    preview_results,
    print_chunk_stats,
    search,
)

# Gets the value for top-k that the query search will need to use
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the persisted RAG vector store.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to return per query.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Loads the vector store once at the start of the script, will need to keep track of which vector store is loaded where and when
    chunks, _, state, index = load_vector_store()

    if not chunks or index is None:
        print("No persisted vector store found. Run `python update_vector_store.py --rebuild` first.")
        return

    model_name = state.get("model_name")
    if not model_name:
        raise ValueError("Persisted vector store is missing the embedding model name.")

    # Loads the same embedding model that was used for the vector store. If changing embedding model, should rebuild the vector store
    model = load_embedding_model(model_name)

    print(f"Loaded persisted vector store with {index.ntotal} vectors.")
    print_chunk_stats(chunks)
    print("Enter a query. Type `exit` or `quit` to leave.")

    # Query loop
    while True:
        try:
            query = input("\nQuery> ").strip()
        except EOFError:
            print("\nExiting.")
            break
        except KeyboardInterrupt:
            print("\nExiting.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            print("Exiting.")
            break

        results = search(query, model, index, chunks, top_k=args.top_k)
        preview_results(results)


if __name__ == "__main__":
    main()
