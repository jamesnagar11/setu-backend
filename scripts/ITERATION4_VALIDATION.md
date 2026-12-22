# Iteration 4 • V7 retrieval and publication validation

## Decision

Use the revised structured-v7 profile for a staged build. Keep the current serving profile until the new snapshot has been verified. This run did not crawl the site, change Qdrant, use a paid service or change .env.

## How to reproduce

Run in PowerShell from the backend repository with the original offline caches and local model weights.

```powershell
$env:HF_HUB_OFFLINE="1"
uv run --offline python scripts/compare_v7.py --development
uv run --offline python scripts/compare_v7.py --holdout
uv run --offline python scripts/check_publication.py
uv run --offline python scripts/test_chats_postgres.py
```

The first two commands save data/development-trace.json and data/holdout-trace.json. A zero in ranks means the expected passage was absent. Positions are dense, sparse, fusion, rerank and selection in order. Each test checks one canonical source or alias and exact answer fragments in one body. Alternative valid answers can be missed. The third command uses only the cached HTML, an isolated temporary SQLite catalog, real E5 embeddings, Qdrant local mode in memory and both local indexes. The fourth uses disposable Docker PostgreSQL. The local Qdrant check does not model server filtering, network delays or HNSW.

## Offline results

The development baseline used the previously saved V7 comparison. I reproduced its 11 misses and traced them before changing retrieval. Four originally selected no anchors. The 75 cases span 25 facts, 14,820 other primary passages and three languages. All six previous candidate misses and all five previous selection misses now pass. One previously passing Hindi question about the computer science department's objectives fell to fourth after reranking. It was not promoted by a special case.

| Development | Original | Revised |
|---|---:|---:|
| Evidence in fused 20 | 69/75 | 75/75 |
| Evidence first | 55/75 | 59/75 |
| Evidence selected | 64/75 | 74/75 |
| EN, Hindi, Hinglish | 22, 21, 21 | 25, 24, 25 |
| Matching anchors / selected | 69/169 | 79/180 |

The holdout contains 16 additional source paths and 48 answerable questions with 14,874 distractors, plus nine negative probes. It was frozen before the retrieval changes. SHA-256 of iteration4_holdout.tsv was 3C4173C6DD31BCA98A8279174BEFD0185E7BAB4C9940EAD4FFA3EE4D16F78056. The 12 HTML pages were reparsed. Four PDFs used cached extracted blocks. The questions came from source inspection, with manual intent labels. Seven two-turn examples use a prior user question and a synthetic history record. The benchmark exercises local resolution, hybrid retrieval, reranking and selection. It excludes live Jev, support expansion, provider generation and voice transport.

| Holdout | Original | Revised |
|---|---:|---:|
| Prepared | 48/48 | 48/48 |
| Dense top 20 | 32/48 | 38/48 |
| Sparse top 20 | 33/48 | 38/48 |
| Fused top 20 | 37/48 | 42/48 |
| First | 24/48 | 29/48 |
| Selected | 32/48 | 41/48 |
| English | 13/16 | 15/16 |
| Hindi | 10/16 | 13/16 |
| Hinglish | 9/16 | 13/16 |
| PDF questions | 9/12 | 11/12 |
| Follow-ups | 1/7 | 6/7 |
| Matching anchors / selected | 32/101 | 41/106 |
| Negative probes with no anchors | 8/9 | 7/9 |
| Median local ranking | 423 ms | 471 ms |
| p95 local ranking | 564 ms | 678 ms |

Local timings include lexical search, ordering precomputed dense scores, fusion, cross-encoder and selection. The first cross-encoder load may occur in the measured loop. After excluding the first measurement, the 47 remaining answerable questions measured 422 to 470 ms median and 545 to 630 ms p95 (inclusive linear interpolation). These are single runs with varying machine load. The 1.5-second pre-generation goal remains unverified. Empty selection is a proxy for abstention. A nonempty result does not establish that the generator would make an unsupported claim. New test questions are needed for further blind validation.

## Changes and remaining risks

- Short table introductions and first data rows can be packed together. DOM paragraphs separated by a list or table no longer jump across it. A local self-link and matching acronym can add a descriptive label to a coded section. Text from menus is not used as a source for a claim.
- Expanded mixed-language vocabulary, fillers and pronouns, stronger section retrieval, and dense protection on weakly translated queries. Exact source IDs, page suffixes, people and expected answers are restricted to evaluation files.
- Keep a qualified cross-channel agreement candidate, retain the relevance floor and reward body-supported headings. When Jev contradicts the speculative query interpretation, locally rerank the existing shortlist once. This adds CPU work on disagreements and cannot recover an absent passage.
- Verify generated email against cited content, expose a single clear HTTPS campus download from the cited passage for document-oriented requests, and restrict the cached document fallback to published V7 bodies. Linked files are references and are not independent evidence of their contents.
- Bounded concurrent acquisition, parser process count tied to CPU with a conservative cap of four by default, and batched SQLite embedding-cache reads. Set --parser-workers to a measured safe count. Native PDF, OCR and model memory can make more workers slower.
- A local 25-page run produced 136 points. Parsing took 2.72 seconds, model loading 7.12 seconds, preparation and local publication 11.14 seconds, index building 0.34 seconds. This is not a full acquisition throughput benchmark.

## Staging

Use the commands in V7_AUDIT.md. Run the full dry run with --quality-cases data/v7-required.json to enforce the 25 public source checks. Review failed, blocked and partial jobs, quality.json and report.json. Confirm source changes instead of removing failed labels to force a pass. Preview and live catalogs are separate. Re-running with --resume reuses the corresponding catalog. Do not point an independent live catalog at a populated collection or use a limited run as a full snapshot.

Before rollout verify acquisition coverage, missing and contradictory evidence, role-specific precision, handling of unknowns, live model citations and warm p95 prior to generation. The lost-ID example needs authoritative procedure coverage. Keyword overlap with tender documents is insufficient.
