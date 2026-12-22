# Iteration 4 • Structured v7

V7 is opt-in. Production data and configuration were left alone. This is an offline retrieval comparison, with no paid requests or live publication.

## Reproduce

From the backend root in PowerShell with local models and the existing baseline caches present, run

```powershell
$env:HF_HUB_OFFLINE="1"
uv run --offline python scripts/compare_v7.py
Invoke-Item .\data\v7-comparison.csv
```

The full baseline deliberately reproduces large encoded payloads. Allow several minutes and several GB of RAM. Use --v7-only for just the two cleaned runs, or --report-only to rebuild the CSV from four existing JSON results. Keep the same cached source snapshot for all results.

## Method

25 new source paths outside the earlier parser audit. 75 questions across English, Hindi and Hinglish, three phrasings per fact. The cases in v7_cases.tsv were prepared from cached pages before measuring. They are source-fragment checks, not independently adjudicated ground truth. The initial run exposed embedded image bytes in the text groups. V7 was then revised and run against the same cases. Treat this as development validation, not a blind release test.

The benchmark keeps 14,820 real background passages unchanged. Each variant uses the same 25 raw HTML files. Fixed uses non-overlapping 144-token windows over v6 primary bodies. Fixed-clean does the same on v7 primary bodies. It retains a page label but loses the local section paths and per-passage aliases. V6 and v7 use the existing soft 144-token grouping target. All use multilingual E5 exact local cosine, SQLite BM25, reciprocal rank fusion to 20, the same local cross-encoder to 12, and the same factual intent policy. A strict match requires the labelled source or alias and all required strings within a single selected body. An alternate source or different wording can be a false negative.

| Method | New candidates | Prepared | Fused 20 | First | Selected | EN / HI / Hinglish | Fragment coverage | Matching / selected anchors | Local p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Fixed | 1837 | 75 | 68 | 53 | 60 | 22 / 18 / 20 | 81.1% | 64 / 163 | 431 / 583 |
| V6 | 2021 | 75 | 67 | 53 | 63 | 22 / 20 / 21 | 84.0% | 68 / 170 | 411 / 552 |
| Fixed-clean | 86 | 75 | 68 | 58 | 62 | 23 / 19 / 20 | 83.1% | 66 / 165 | 469 / 641 |
| V7 | 133 | 75 | 69 | 55 | 64 | 22 / 21 / 21 | 85.3% | 69 / 169 | 434 / 584 |

Timings include local ranking from precomputed dense scores, lexical search, fusion, reranking and selection. They exclude embedding, cosine computation, network, chat, Jev, expansion and generation. Single sequential runs on a shared computer cannot establish a latency win. Eleven v7 misses split into six absent from the fused pool and five lost after fusion. V7 recovered two v6 misses and lost one v6 hit. Clean fixed leads on first position. No evidence of a universal winner. One page with two inline images dominates the candidate reduction. Do not extrapolate storage savings.

## Pre-publication review

V7 separates reference-only assets before packing, keeps raw extraction and spans, links section assets locally and embeds only canonical body records. Scoped fingerprints protect distinct headings, links and assets. Every duplicate occurrence remains in the catalog with a canonical ID. The canonical point carries source aliases. Its location and parent relationships are those of the canonical copy. The quality report checks span counts, primary control/error/encoded text, indexing errors and an empty index. It counts short and label-heavy bodies without automatically rejecting short facts. Optional --quality-cases takes a JSON object mapping exact source URLs to required strings, all needed in one primary body. Missing required sources block upload. Unlabelled acquisition failures are reported separately and need review. This check does not assert answer correctness or retrieval recall.

For a local preview with no Qdrant writes, run the following in a new PowerShell session. The preview fetches source pages.

```powershell
$env:SETU_CORPUS="structured-v7"
uv run python scripts/ingest.py --dry-run --limit 50
Get-Content .\data\structured-v7\ingestion\preview\quality.json
uv run python scripts/chunk_review.py --current v7 --previous pilot --preview --output data/preview-review.html
```

The HTML compares only identical matching pages. A different sample can have zero matches. Omit --limit for a full preview. For the full preview or live run use --quality-cases data/v7-required.json if you want to enforce all 25 benchmark labels. Old facts may have changed. Inspect missing URLs before deciding whether those labels are still valid.

When you choose to publish, run in that session

```powershell
uv run python scripts/ingest.py --resume --quality-cases data/v7-required.json
uv run python scripts/build_context_index.py data/structured-v7/ingestion/live/catalog.sqlite
uv run python scripts/build_bm25.py
```

The live catalog is independent of preview. It reacquires sources and runs the checks again before preparing setu_campus_structured_v7. Use the same default live catalog on retries. Check report.json, quality.json and the verified remote point count before serving. V7 reconciles the whole local snapshot on every run. Uploads use existing acknowledgement and vector caching. A live publication is not an atomic collection swap. Keep the previous serving profile until the new snapshot and both indexes are verified. Closing the PowerShell session leaves the configured default unchanged.
