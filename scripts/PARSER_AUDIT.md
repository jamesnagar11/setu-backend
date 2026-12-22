# Iteration 4 · Parser and retrieval experiments

## What went wrong

A hidden Breadcrumb heading escaped its navigation branch on a real lab page. The equipment list survived extraction but inherited the breadcrumb, so the old classifier assigned it to navigation. This is a different failure from an unavailable source, a missing embedding or a weak rerank. Another real failure was column-major PDF text. Reading page 8 of the cached B.Tech ordinance directly with page_blocks now produced a single table row beginning with 12.2. and its extra courses clause.

The reported DSP query is a regression check. No lab URL, equipment name or question triggers a special production rule. Preserve cross-site sources because some hold referenced documents. Use source scope for provenance, preserve short facts with less label text, keep navigation for traceability, and require body-role candidates in structured-v6 dense workflow searches. A raw E5 similarity is a ranking signal, never a probability that a passage answers the question.

HTML heading scopes follow containers, including for linked assets and fallback text. Real lists retain their introductions. PDFMiner lines inside recognized grids are assigned by geometry, then cells are sorted into rows with source coordinates. Unknown grids, ambiguous cells and image records remain available. No global switch to Docling-first was evaluated. Borderless tables, OCR and mixed columns can still fail. For background see [pdfplumber table geometry](https://github.com/jsvine/pdfplumber/blob/stable/README.md) and [Qdrant payload indexing](https://qdrant.tech/documentation/manage-data/indexing/).

## Local comparison

Run from the backend with the cached originals, default catalog, matching context and BM25 indexes and local E5 and mMARCO models. No remote calls are needed. The script stores temporary embedding arrays under .pytest_cache.

~~~powershell
$env:HF_HUB_OFFLINE="1"
uv run --offline python -X utf8 scripts/parser_audit.py
~~~

The first 20 CSV targets include 10 indexed, 5 failed, 3 blocked, one reference-only and one partial job. The replay also takes the first 20 distinct parent URLs and sources for the question set. It deduplicates index.php aliases. There are 45 available source documents and 14,319 background body records from the older index. Do not interpret unavailable pages as a parser failure or bypass robots exclusions.

Variant 0 reconstructs compact-v5 from cached blocks with the earlier list-role behavior. Variant 1 reparses cached HTML where available and assembles rows from stored PDF geometry. Both use the same updated query processing, local exhaustive dense ranking, FTS5, RRF, cross-encoder and manually supplied fact/list policy. It is an approximation of the pipeline before expansion, without remote ANN, Jev, conversation history or answer generation. The reranker receives a simplified combined heading. This isolates parser changes from variable network and provider latency.

A hit requires the expected source and all required text fragments in one passage, with a guard against confusing a numbered clause and its subclauses. Output digits indicate dense top 20, BM25 top 20, fusion top 20, reranked top five and selected anchors. Matrix rows are English, Hindi and Hinglish. The 36 phrasings cover 12 fact groups, mostly technical labs. They are new relative to the original small benchmark but were inspected during development. Treat this as a regression set, not blind validation, answer accuracy or a comparison with fixed windows.

| Variant | Dense | BM25 | Fused | Reranked | Selected |
|---|---:|---:|---:|---:|---:|
| Reconstructed v5 | 15 | 13 | 17 | 17 | 17 |
| Structured v6 | 28 | 24 | 33 | 33 | 31 |

Selected source and passage hits by language were 6/12, 5/12, 6/12 for v5 and 11/12, 8/12, 12/12 for v6. The three separate DSP checks went from zero to three hits. Both variants rejected all three invented identifier probes. This limited negative set cannot establish broad abstention quality. Three Hindi questions missed fusion entirely (simulation software, AI research and the ordinance). Two questions reached the top five but lost the expected passage during selection (Hindi radio and English oscilloscope). The replay reported a decoding warning on cached input. The next evaluation needs new topics, more Hindi queries and non-identifier negatives.

## Latency

Two five-turn warm runs on the original collection used real remote PostgreSQL in a disposable schema and real Qdrant reads. The probe includes follow-ups and topic changes. Each run excluded the cold turn and found the expected excerpts on all five warm turns. No paid classifier or generation ran. These measurements cannot establish live v6 latency.

| Run | Warm milliseconds before provider | Median | Under 2 s |
|---|---|---:|---:|
| 1 | 2166, 1956, 1195, 1674, 1663 | 1674 | 4/5 |
| 2 | 2090, 1583, 1203, 1628, 1780 | 1628 | 4/5 |

The first run's slowest turn included 483 ms admission, 777 ms on the slower parallel retrieval branch, 635 ms reranking and 260 ms expansion. The revised PostgreSQL checkout uses one asyncpg health statement. One SQL statement locks the owned chat, checks the session, accepts the turn and allocates its message sequence. Duplicate or invalid requests take the slower validation path. Network conditions varied, so avoid attributing the entire elapsed change to SQL. Do not reduce evidence counts just to pass the timing target.

## Regression checks

The backend suite passed 194 tests with 3 skipped using SETU_CORPUS=default and INTENT_ENABLED=false. The separate Docker PostgreSQL runs passed 84 tests with one skip each for fresh and legacy databases. The final replay included 905 v5 and 860 v6 sample body records.

## Safe preview and later publication

In a new PowerShell window, start with a preview. This fetches up to 20 seeds, prioritizing parent pages. The offline comparison above is the test of literal CSV targets.

~~~powershell
$env:SETU_CORPUS="structured-v6"
uv run python scripts/ingest.py --dry-run --limit 20
Get-Content data/structured-v6/ingestion/preview/report.json
~~~

Only when ready to publish, use this separate collection and then build both local indexes from its acknowledged points. Inspect failures and coverage before switching the serving process. The preview and live catalogs are separate. Keep all three commands on the same profile. No deletion of existing points is required.

~~~powershell
$env:SETU_CORPUS="structured-v6"
uv run python scripts/ingest.py --resume
uv run python scripts/build_context_index.py data/structured-v6/ingestion/live/catalog.sqlite
uv run python scripts/build_bm25.py
~~~

The new collection is setu_campus_structured_v6. Restart test processes with the same profile. Close this PowerShell window to return to the prior environment. Shared parsing code also affects newly processed sources under older profiles. Existing stored points do not change automatically.
