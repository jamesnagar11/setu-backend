# Campus ingestion

From the backend root on Python 3.12:

```powershell
uv run python scripts/ingest.py --dry-run --limit 12
uv run python scripts/ingest.py --resume
```

The first command writes preview evidence locally. The second processes the manifest and its directly referenced assets, then writes searchable evidence to the Qdrant collection `setu_campus_v1`. Supply `QDRANT_CLUSTER_ENDPOINT` and `QDRANT_API_KEY` in the backend environment. Allow disk space for the original downloads, model weights, and extracted evidence. The model downloads on first use. Chrome supports rendered sites, LibreOffice's `soffice` supports legacy DOC conversion, and Tesseract with English and Hindi language data supports bilingual image OCR.

The live catalog is `data/ingestion/live/catalog.sqlite`. The `edges` table connects referring pages to targets. The `assets` table maps URLs to original bytes under `data/ingestion/originals/<digest>`. The `evidence` table contains chunk text, locators, source relationships, quality flags and IDs. `report.json` lists per-URL outcomes at the end of a run. During a run, query `SELECT status, count(*) FROM jobs GROUP BY status` for progress. A partial or failed run returns a nonzero exit code. Resume uses saved extraction and deterministic point IDs. Keep originals and the catalog together when backing up.

For later search, encode questions with the same E5 revision using the `query: ` prefix. Stored 384-dimensional passage vectors use cosine similarity. Use `document_id`, `section_id` and `position` for context expansion and cite the source locator. An asset filename or referring caption alone provides discovery evidence about the file.

After an upload outage, run `uv run python scripts/ingest.py --resume --publish-only` to publish previously extracted documents without fetching the sources again. SQLite records each acknowledged batch so a restart can skip identical points.

## Routing and failure policy

The scheduler builds a canonical parent-to-target graph and drains it with 24 workers. Fetching is limited to 12 downloads globally and two per host. Each source goes through fetch, format detection, extraction, structure-aware batching, and publication. Binary parsing runs in a separate process pool with a per-file timeout. A source that fails has an individual catalog outcome so remaining sources continue.

HTTP, DNS, and Qdrant transport failures receive bounded retries. Public access restrictions become blocked outcomes. The parser uses file signatures, MIME information, and extensions. Word uses OOXML structure, legacy Word uses LibreOffice or antiword, and PDFs use a digital text fast path or layout extraction. A downloaded binary that cannot be interpreted can still be indexed as a clearly labeled file reference with its parent context. Missing table headers are flagged in the indexed payload. Complex PDFs retain native text regions with page coordinates independently of table detection. Image-only pages use OCR where available. Run --resume after updating the extractor to reparse saved originals before publishing. Model and database configuration errors are run-level failures, and saved source work can be reused after correction.

For a new manifest, use a separate output directory to isolate its catalog. Use a separate Qdrant cluster and output directory for a completely isolated live deployment. Dry runs never write to Qdrant. The complete live collection and the outcomes for this manifest are different counts: a source may have multiple chunks, and aliases may share one indexed document.


### Coverage and upgrades

Run `uv run python scripts/ingest.py --resume` to apply extractor version 3 to cached originals. Each window of up to 24 resources is indexed before the next acquisition window. A final pass reconciles links and aliases. Preview uses the local catalog only.

Each child carries its parent ID, ordered span IDs, source offsets, locators and asset references. SQLite stores complete parent spans, reusable embeddings and acknowledged uploads. The report separates source failures, uncovered inventoried spans and pending points. An unreadable or inaccessible source can yield only a reference or failure outcome. Coverage measures the readable inventory, not the accuracy of OCR.
