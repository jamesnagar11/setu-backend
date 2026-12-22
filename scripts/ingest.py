import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from app.rag.corpus import corpus
    from app.rag.ingestion.processor import run

    parser = argparse.ArgumentParser(description="Index IIIT Bhagalpur campus evidence")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/iiitbh_urls.csv")
    parser.add_argument("--output", type=Path, default=corpus.directory / "ingestion")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Save evidence locally without publishing vectors",
    )
    parser.add_argument(
        "--publish-only",
        action="store_true",
        help="Publish saved extraction without contacting source sites",
    )
    parser.add_argument(
        "--quality-cases",
        type=Path,
        help="V7 only. JSON mapping source URLs to required answer fragments in one primary passage.",
    )
    parser.add_argument(
        "--parser-workers",
        type=int,
        choices=range(1, 17),
        help="Parser process limit. Default uses half the CPU count up to four.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--retry-transient",
        action="store_true",
        help="Resume temporary fetch failures from an existing live catalog",
    )
    args = parser.parse_args()
    if args.quality_cases and not corpus.curated:
        parser.error("--quality-cases requires SETU_CORPUS=structured-v7")
    if args.retry_transient:
        if args.limit is not None or args.dry_run or args.publish_only:
            parser.error(
                "--retry-transient requires a live run without --limit or --publish-only"
            )
        if not (args.output / "live/catalog.sqlite").is_file():
            parser.error("Select an existing live catalog with --output")
        args.resume = True
    print(
        f"Corpus {corpus.SETU_CORPUS} | {args.output} | {'preview' if args.dry_run else corpus.collection}",
        flush=True,
    )
    sys.exit(asyncio.run(run(args)))
