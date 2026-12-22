# Setu · Iteration 4 retrieval audit

## Latest full-stack check

The final five-question retest used remote PostgreSQL, the original Qdrant collection, local E5 and mMARCO, paid Jev and the pinned OpenRouter model nvidia/nemotron-3.5-lightning:free with reasoning effort none. It reused the initial fresh phrasings to check regressions. The separate 6328 ms warmup was excluded. The disposable schema was removed. All five turns completed with the expected excerpts present, but only 3/5 reached generation under two seconds. Median 1855 ms, interpolated p95 2347 ms. These five samples do not establish tail latency at scale.

| Question | Admission | Dense | BM25 | Jev | Rerank | Expand | Before model | First raw text | First visible | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First-year backlog | 765 | 438 | 733 | 447 | 658 | 226 | 2395 | 3785 | 4264 | 6642 |
| NCC ministry in Hindi | 1017 | 637 | 572 | 400 | 240 | 247 | 2154 | 2692 | 2852 | 4101 |
| Directorate count follow-up | 827 | 257 | 221 | 331 | 392 | 28 | 1516 | 2051 | 2219 | 3329 |
| Switch to non-GATE aid | 799 | 245 | 236 | 308 | 510 | 215 | 1781 | 2470 | 2685 | 3842 |
| Sponsored category follow-up | 831 | 281 | 251 | 306 | 524 | 207 | 1855 | 2519 | 2839 | 4006 |

All times are milliseconds. Dense and sparse search overlap each other, and Jev overlaps the search and reranking branch. Its latency was hidden on all five turns. Database admission and search variance explain most of the misses. Measure again with database, API and Qdrant colocated before expecting a hard bound. Two Jev intent decisions fell back to other. The two follow-ups linked to the previous exchange and the topic switch did not. The Hinglish financial aid query received an English answer.

The last response cited the regular category even though another retrieved passage covered sponsored students. A subsequent guard suppresses claims that repeat a newly introduced term found only in another passage. It preserves original evidence identifiers during generation and does not silently switch citations. This guard was tested offline after the paid run. It can abstain on paraphrases and cannot verify general entailment. No additional generative call was added before generation.

## Remote workflow measurement

The synthetic probe uses the configured PostgreSQL server in an isolated schema, the existing Qdrant collection and the actual SQLite indexes. It excludes startup and a separate warmup. Timings start at workflow entry and include authorization, message acceptance, memory and retrieval. Authentication at sign-in, voice transcription, first visible text and final persistence are outside this interval. Each series has only five sequential samples. No service-level guarantee follows from this.

| Matched control questions | Before generation, ms in order | Median | Under 2 s | Expected excerpts |
|---|---|---:|---:|---:|
| Original database path | 2902, 2176, 3008, 2585, 2380 | 2585 | 0/5 | 3/5 |
| Batched admission and revised references | 1936, 1315, 1471, 1530, 1535 | 1530 | 5/5 | 5/5 |

Both control runs used stub generation and disabled Jev. SQL statements counted before generation fell from 10 on the first turn and 11 on later turns to 2 and 3. The admission transaction locks the owned chat, checks the session, claims an idempotent turn, allocates its sequence, inserts the user message and reads a bounded snapshot. The commit precedes remote classification or generation. The snapshot joins recent turns with their messages, tool records and latest eligible summary. It cuts database round trips while preserving the previous history boundaries.

Five new phrasings then exercised Jev and the free OpenRouter router. The model configuration proved unreliable. Jev took 274–523 ms in parallel with retrieval. Two responses had low intent confidence. Neither made an extra generative call to classify the question.

| Synthetic case | Before LLM, ms | Required text in prompt | OpenRouter result |
|---|---:|---|---|
| English, backlog and semester registration | 1887 | Yes | Output limit |
| Hindi, NCC ministry | 1385 | Yes | HTTP 400 |
| Hinglish, directorates follow-up | 1061 | No | Output limit |
| Hinglish, switch to M.Tech financial assistance | 1381 | Yes | Output limit |
| English, sponsored candidates follow-up | 1330 | No | Output limit |

The median was 1381 ms. All reached the generator in under two seconds and none completed. The earlier rule skipped failed turns entirely. Now an immediate failed turn can supply its student question for reference resolution. A failed assistant response never becomes evidence. Jev can classify continuity in the same request as intent. When uncertain, the workflow retains the local decision.

The follow-up check pinned nvidia/nemotron-3.5-lightning:free with optional reasoning off and **disabled Jev** to avoid additional charges. All five completed with required excerpts present. Times were 1903, 1645, 1213, 1410 and 1606 ms before generation. Four cited answers had supporting passages. The first asked for unnecessary clarification despite an explicit rule. After revising the prompt that question received a supported answer, but the additional warm run took 3081 ms before generation, including 1210 ms on the sparse branch and 663 ms on expansion. These spans include database/network calls. This result disproves a hard two-second ceiling. The first HTTP 400 cause was not established.

A subsequent optimization batches local SQLite reads in groups of 64. Per relation, ranking r items into a window of w = support count + 3 now costs O(r log w) comparisons with O(w) retained ranked items, versus sorting and storing all r. The relation ID map still scales with bounded fan-out. Small sections preserve all candidates. Six large sections with 832, 668, 618, 583, 531 and 346 members returned exactly the same candidate lists as the earlier implementation. Across seven warm repetitions, median time for the entire local group fell from 253.32 to 120.71 ms. Peak Python allocations measured separately fell from 2,226,970 to 591,528 bytes. These measurements exclude remote transfers, embedding and model generation. Already verified dense and sparse payloads are reused only within the active workflow. Missing or changed metadata requires a live read.

## Comparing chunking strategies

~~~powershell
uv run python scripts/ingestion_experiment.py --rerank
~~~

Read-only development experiment on 16 source documents and 18 questions. The same cached extraction supplies each variant. It includes HTML, lists, tables, PDFs, a graphic and a DOCX brochure. Retrieval uses multilingual E5, local exhaustive similarity, SQLite FTS5, reciprocal rank fusion with duplicate suppression and local mMARCO reranking on the first 20 candidates. A hit requires the annotated document and every required text fragment together in one passage. MRR averages the reciprocal of the first matching rank, with a miss worth zero. The experiment stops before policy selection and relationship expansion. It evaluates the combined packaging and indexing policy. It is not a blind test of answer accuracy or the cloud ANN index.

| Layout | Searchable passages | Fusion hits in top 5 | Reranked first | Reranked top 3 | Reranked top 5 | Reranked MRR |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 224 | 176 | 15 | 13 | 17 | 18 | 0.835 |
| Fixed 224 with 32 overlap | 201 | 18 | 13 | 16 | 16 | 0.812 |
| Structural 208 | 480 | 16 | 15 | 17 | 18 | 0.903 |
| Structural 144 for records, 208 for prose | 557 | 15 | 15 | 17 | 18 | 0.894 |
| Compact structural 144 | 564 | 15 | 16 | 17 | 18 | 0.921 |

Compact structural passages rank highest on this small reranked set. The soft target respects headings, scope and region boundaries, and preserves complete table rows and list items up to the encoder limit. It costs 17.5% more searchable passages than structural 208 here. Fixed overlap had the best pre-reranking top-five coverage. Keep reranking enabled when evaluating compact. No layout wins every metric.

The design draws on [Google Search passage ranking and deduplication](https://developers.google.com/search/docs/ranking/ranking-systems-guide) and [Google Cloud's layout-aware parsing](https://docs.cloud.google.com/generative-ai-app-builder/docs/parse-chunk-documents). It uses existing campus material and cannot supply a fact missing from the corpus. The current 26,021-point collection was left intact.

## Trying compact-v5 later

Run in a separate PowerShell window in the backend root. The profile chooses a new collection named setu_campus_compact_v5 and separate local directories under data/compact-v5. It rejects incompatible upload catalogs. First preview a small batch without publishing.

~~~powershell
$env:SETU_CORPUS = "compact-v5"
uv run python scripts/ingest.py --dry-run --limit 12
~~~

To stage the full revision, first check that Qdrant has room for a second collection. The following commands fetch sources and write the separate collection. Inspect the live report for failed, blocked and partial jobs. Stop ingestion before building the two local indexes. For an interrupted run, repeat the first command.

~~~powershell
$env:SETU_CORPUS = "compact-v5"
uv run python scripts/ingest.py --resume
uv run python scripts/build_context_index.py data/compact-v5/ingestion/live/catalog.sqlite
uv run python scripts/build_bm25.py
uv run python scripts/benchmark_evidence.py --postgres
~~~

To use the original collection again, set the profile to default and restart the workflow. Keep the local .env profile unchanged during comparisons.

~~~powershell
$env:SETU_CORPUS = "default"
~~~

## Earlier baseline and original corpus commands

Run in the backend root. A fresh CLI process loads the models again. Compare questions in one process, excluding the first one.

```powershell
uv run python scripts/ingestion_experiment.py
uv run python scripts/benchmark_evidence.py --postgres
uv run python scripts/hybrid_check.py --intent list_retrieval "What branches are available at the college?" "Which companies recruit students from IIIT Bhagalpur?" --full
```

The first command uses only local extraction records and cached E5 weights. The second reads the configured Qdrant collection, runs the graph and uses disposable Docker PostgreSQL 16. Omit `--postgres` for an in-memory SQLite fixture. The third command prints the actual selected anchors and supporting passages. All three avoid generation, paid classification and writes to the configured PostgreSQL database or Qdrant. Treat source text printed with `--full` as untrusted.

For a manual test with the configured remote provider use `uv run python scripts/workflow_check.py --allow-remote --timings`. This creates real chat records, sends conversation context and evidence to the configured provider, and can spend classifier and model credits. See [workflow privacy and settings](WORKFLOW.md). Use a fresh API key if an old one has been shared.

## Source coverage comes first

The local snapshot has 26,021 acknowledged points. The prior index contains 14,368 distinct bodies. Of the 26,021 rows, 14,577 have fewer than 60 body characters. Only 72 repeated bodies account for 7,548 rows at 16 or more occurrences each. Some short rows are important facts. Filtering on length alone would lose them.

The ingestion catalog has 1,084 indexed, 35 duplicate, 21 partial, 340 reference-only, 480 failed and 395 blocked jobs. Span coverage only measures extracted material. For example, 341 unique pages refer to the training and placement site, but its home page failed acquisition. A fresh check of the HTTPS robots file returned 503. The [robots standard](https://www.rfc-editor.org/rfc/rfc9309.html#section-2.3.1.4) calls for treating unreachable robots rules conservatively. The fetcher follows bounded redirects with a public-destination check and records the HTTP error on retries. New reports include `linked_gaps` ordered by the number of referring pages. Review failed high-traffic sources before judging whether a missing answer is a ranking error.

## Chunking experiment

The same 13 stored sources supplied admissions, tables, lists, academic calendars, a graphic and distracting PDFs including financial and insurance documents. The experiment starts from extracted blocks. It does not test fresh downloads, OCR accuracy or the new HTML parser. All variants use the same literal questions with multilingual E5 Small and exhaustive local similarity over this small sample. Each of 12 checks requires both the annotated source and all required text fragments in one passage. MRR is the mean reciprocal rank of the first strict match.

| Policy | Candidate passages | Hit in first five | MRR |
|---|---:|---:|---:|
| Published records | 407 | 7/12 | 0.590 |
| Fixed 224 tokens | 93 | 9/12 | 0.634 |
| Revised structure and search roles | 291 | 10/12 | 0.734 |

The revised combination did best on this development set. It tests packaging and eligibility together. It cannot isolate the effect of either change alone. Adding campus synonyms to the dense query lowered the revised result to 9/12 and 0.693 MRR. Dense search keeps the literal resolved query. BM25 and reranking can use a small multilingual vocabulary to find alternate spellings and related terms. The vocabulary supplies no campus answers.

Version 4 keeps section, region, caption, span IDs, offsets and parent relationships. A 208-token soft target groups short coherent blocks. Substantial paragraphs can stand alone, with a short lead-in. Oversized OCR blocks use bounded work per split and prefer sentence or word boundaries. Individual rows and list items can exceed the target up to the embedding limit. The search prefix uses a short local heading with a 40-token cap. HTML list items carry their own links. The original title and text remain available independently.

## What is active now

The existing Qdrant collection has **not been rewritten**. The local `data/bm25_v2.sqlite` file has an inventory of all 26,021 records. The search roles are 14,999 body passages, 3,227 headings, 3,496 navigation fragments, 3,075 references and 1,224 repeated fragments. Only body passages serve as primary anchors. References can support an anchor. Search eligibility can be imperfect, especially on unusual menus or meaningful boilerplate.

The workflow reads live Qdrant text and identity fields and verifies text fingerprints and source metadata against the local projection. This avoids repeatedly transferring full extraction metadata. Stale or inconsistent data requires rebuilding. The legacy dense diagnostic `retriever_check.py` still exposes direct cosine similarity. For actual workflow decisions use `hybrid_check.py`.

The [multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-small#faq) explains the narrow cosine range. The project already uses the required query and passage prefixes. A cosine of 0.88 does not mean 88% answer confidence. The [cross-encoder documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html) also distinguishes model scores from calibrated probabilities.

- Dense and lexical search overlap. The classifier runs alongside the entire search branch. Reciprocal rank fusion deduplicates passages before the local cross-encoder processes up to 20 candidates. The policy considers up to 12.
- The reranker picks one query-focused 96-token region per body, scores pairs bounded to 128 tokens in batches of four and returns the original full passage for evidence. This avoids evaluating many overlapping windows and taking their highest score. A relevant clue outside the selected window may still be missed.
- The support score combines the model signal, body coverage and query-specific evidence checks. Examples include exact identifier mismatches, empty fields, weak third-party matches and whether a list actually enumerates items in context. Raw cosine, rank fusion, logit and support stay distinct. A result never receives a high score just because it ranked first. The weights are heuristics, with no statistical calibration.
- Only qualified anchors expand. The intent determines the relation priorities, maximum count and evidence budget in [policy.py](../app/workflow/policy.py). Scope and split continuations still matter when their individual cosine is low. The prompt uses whole unique anchors and admits whole supports within budget.
- When all scores fall below `SEARCH_MIN_RELEVANCE` (default 0.10), the graph keeps up to three weak diagnostic matches, skips expansion and supplies an empty citation set. The LLM can acknowledge the gap or ask for clarification. Weak matches cannot be cited. Reranking must be enabled for this check. A passing score still needs evidence review. Unsupported prose or incorrect source applicability remains possible.

The classifier and search overlap, so the slower branch controls the join. Cost after retrieval is bounded by the candidate count, pair length and chosen support fanout. Large posting lists, broad filters, remote fallback and queueing still depend on the corpus or load. The local ONNX session serializes reranking. Single-session timings cannot establish throughput at scale.

## Benchmark results

Eight matched warm retrieval-only runs before optimization took 3,688 / 3,664 / 2,752 / 4,282 / 588 / 1,488 / 2,759 / 3,650 ms. After compact reads and bounded reranking, before the final support check, the same sequence took 1,287 / 1,051 / 999 / 1,328 / 442 / 1,068 / 1,263 / 1,282 ms. The medians were 3,204.5 and 1,165.5 ms. These single runs cover recruiters, branches, hostel fees, the institute name, transcripts, a coordinator, departments and recruiters again. They include network variation. They exclude turn acceptance, memory and generation.

The final benchmark ran 27 sequential warm single-turn requests through LangGraph with local Docker PostgreSQL 16 and the original 26,021-point remote collection. It replays intent labels for all eight policies and intercepts the first provider request after constructing the actual message envelope. Each question gets a fresh test chat. The one warmup took 4,072 ms after the retriever opened and is excluded. This measures neither full process startup nor paid classification, remote chat storage, concurrent load, tool execution, voice latency or first generated text.

| Measurement | Result |
|---|---:|
| Pre-generation median | 1,047 ms |
| Pre-generation p95 | 1,346 ms |
| Slowest warm turn | 1,379 ms |
| Under 2 seconds | 27/27 |
| Median memory read | 12 ms |
| Median dense / BM25, overlapping | 238 / 180 ms |
| Median reranking | 495 ms |
| Median expansion | 182 ms |
| Median evidence preparation | 1 ms |

The annotated source and required excerpts appeared together in the first five evidence items in 12/12 development and 6/6 additional checks. This is a small, manually annotated, snapshot-specific test. The additional cases were reused for regression checks. It measures one relevant passage somewhere in the first five. It does not measure precision over all passages, completeness of a list, current policy or answer correctness. All three fabricated negative controls produced zero citable evidence. Six further diagnostic questions are unlabelled. In particular the placement coordinator question still surfaced role-related information without proving who holds the position.

Three different company-list phrasings in the current collection returned only diagnostic matches, with top support scores of 0.016, 0.069 and 0.031. An ordinary request for available branches retrieved the admissions page at 0.255. These outcomes can change after publication. The implementation has no per-question answer map or recruiter-specific cutoff. The bilingual vocabulary, source preference, structural tests and thresholds are fallible, especially on atypical layouts, narrowly scoped facts and multilingual paraphrases. Review fresh positive and negative examples after every substantial corpus change.

## Publishing later

Existing search improvements work now after restarting the CLI. No reset or republish is required for these checks. New chunk boundaries apply on reprocessing. A cached extraction can retain the previous parser's link metadata. To apply the new HTML parser, use fresh extraction. Avoid treating `--resume --publish-only` as a preview. It can replace published points and remove superseded point IDs. Back up the catalog and collection or stage changes in a separate collection before replacing a live dataset.

After an intentional publish, rebuild the local indexes against the matching catalog, with writes stopped, then restart the application. Adjust the path if using a different ingestion output.

```powershell
uv run python scripts/build_context_index.py data/ingestion-fresh/live/catalog.sqlite
uv run python scripts/build_bm25.py
```

Both rebuild commands operate locally. Keep the catalog and indexes together on every serving machine. The structural index stores a local path, so rebuild it after moving the catalog. Run the evidence benchmark again after publication. Recheck labels against the new sources before drawing conclusions about changes in quality.
