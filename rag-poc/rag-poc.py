from __future__ import annotations

import sys

from query_vector_store import main as query_main
from update_vector_store import main as update_main

USAGE = """usage: rag-poc.py {update,query} [args]

Compatibility entrypoint for the modularized RAG PoC.
"""


def parse_command(argv: list[str]) -> tuple[str, list[str]]:
    if len(argv) < 2 or argv[1] in {"-h", "--help"}:
        print(USAGE)
        raise SystemExit(0)

    command = argv[1]
    if command not in {"update", "query"}:
        print(f"Unknown command: {command}\n")
        print(USAGE)
        raise SystemExit(2)

    return command, argv[2:]


def main() -> None:
    command, remaining = parse_command(sys.argv)
    sys.argv = [sys.argv[0], *remaining]

    if command == "update":
        update_main()
        return

    query_main()


if __name__ == "__main__":
    main()
  
