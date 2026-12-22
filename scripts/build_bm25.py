"""Build BM25 without network access or changes to Qdrant."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.rag.services.retrieval.lexical import build

if __name__ == "__main__":
    print("Indexed", build(), "passages")
