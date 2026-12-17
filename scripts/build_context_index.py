"""Build an optional local accelerator without changing Qdrant or embedding again."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.rag.services.retrieval.index import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Live ingestion catalog.sqlite")
    args = parser.parse_args()
    print(f"Indexed {build(args.catalog)} acknowledged points.")
