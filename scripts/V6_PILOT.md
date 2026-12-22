# Iteration 4 · Structured-v6 pilot

## Recommendation

Keep the current production corpus untouched. A small pilot is available as SETU_CORPUS=pilot-v6. It uses 31 cached public HTML pages from the institute and has 968 acknowledged Qdrant points in setu_campus_pilot_v6. Its local catalog, context and lexical files are under data/pilot-v6. This is separate from structured-v6, compact-v5 and default. The complete structured-v6 collection did not exist at preflight. The old 497-point compact-v5 and 26,021-point default collections were left alone.

## What failed

| Original miss | Diagnosis and change |
|---|---|
| Radio equipment in Hindi | Correct source, but an overview beat the list entry with the model. Its 0.092 support was below the absolute and relative floors. Use technical spelling variants and give context-matched concrete records additional weight. |
| Oscilloscope in English | The answer was fourth after reranking. Three generic descriptions filled the factual slots. The same record scoring change promotes the specific model. |
| Simulation software in Hindi | Neither branch surfaced the table. Match borrowed words by consonants derived from the actual vocabulary, including spelling variants. |
| Multiple agents in Hindi | The target was 624th in dense search. Individual transliterations had collisions. Reserve sparse space when otherwise ambiguous borrowed terms occur together. |
| Ordinance in Hindi | Dense rank 628. Searching independent digits lost the clause. Reserve space for numeric phrases, verify the exact boundary and expand general academic terms. |

The original 36-question regression set went from 31 to 36 selected source-and-passage hits in the expanded comparison. Hindi BM25 went from 2 to 10 out of 12. The separate three DSP inventory checks passed. Compared runs use slightly different distractor sets. No page-specific routing, examples, equipment answers or extra LLM calls are used by serving code. The English and Hindi vocabulary contains explicit language aliases, and phonetic matches are approximate. This is not a translation model.

## Fixed windows versus structural boundaries

A new set of 60 phrasings covers 20 facts, three languages per fact. It was unseen on the first run and became a regression set during tuning. Cases include campus facilities, institute history, policy, scholarships, technical support and lab questions. The combined offline experiment used 33 source documents and 14,726 background body passages. An answer must occur in the correct source and contain all annotated fragments in a single passage. This strict label can penalize a valid alternate source. The three invented identifier negatives selected no anchors for either method.

Both branches receive the same cleaned text. Fixed windows concatenate each document's answer-bearing bodies and divide them at 144 tokenizer tokens without overlap. Structured-v6 packs intact items with a soft target of 144 tokens. Both use E5, BM25, fusion, the cross-encoder and the same policy labels. This isolates passage construction, not acquisition or final answer correctness. The offline experiment uses exact dense ranking, simplified title metadata and a fixed intent per question, without Jev or expansion.

| Final replay, 60 new questions | Fixed | Structured |
|---|---:|---:|
| Searchable sample bodies, 33 documents | 195 | 367 |
| Dense hit at 20 | 48 | 55 |
| BM25 hit at 20 | 50 | 48 |
| Fused hit at 20 | 56 | 57 |
| Reranked hit at 5 | 56 | 56 |
| First selected passage correct | 48 | 50 |
| At least one selected passage correct | 54 | 53 |
| Selected hits by English / Hindi / Hinglish | 19 / 17 / 18 | 19 / 17 / 17 |
| Mean reciprocal rank of selected evidence | 0.850 | 0.858 |
| Mean fraction of required fragments in selected source | 90.0% | 88.3% |
| Strict matches among all selected anchors | 57/115 | 59/122 |
| Mean selected body characters per question | 1,419 | 1,196 |
| Offline scoring p50 / p95 in ms | 539 / 643 | 540 / 702 |

The first run also scored 54 vs 53 selected hits. Across the old 36 plus new 60, fixed scored 85/96 and structured scored 89/96. Keep the two sets separate when judging generalization. Structural packing improved first-hit ranking and shortened context but used 88% more sample bodies. It did not win on new-set completeness. Timing covers ordering local scores, FTS search, reranking and selecting, excluding embedding, matrix multiplication, external I/O, expansion and generation. Other checks ran concurrently during parts of the replay. Do not infer a speed win.

Seven unresolved cases cluster around the institute partnership, campus ATM, network support and visitor rules. Three are variants of the partnership question alone. These need independent judgments and more diverse unseen sources before promotion. No full-corpus or fixed-window live rollout was performed.

## Live workflow

Remote PostgreSQL used a fresh disposable schema. Qdrant served the pilot. Five synthetic questions used TypeSafe Jev and the configured free OpenRouter model. The first model load was excluded. All five classifications completed. All five prompts contained the expected fragments. The figures below precede the last tokenizer batching, connection reuse, phonetic and Hindi brevity refinements. They are the paid-classifier run, not a guarantee for the final code.

| Question | Pre-generation ms | Result |
|---|---:|---|
| Guest room price and tax | 1494 | Cited correct price and GST exclusion |
| Hinglish room-count follow-up | 1390 | Linked correctly, cited 9 rooms |
| Hindi campus ATM location | 1244 | Correct building in evidence, model hit output limit without a visible answer |
| Hinglish anti-ragging procedure | 1829 | Cited online submission, brief |
| Actuator list | 1601 | Cited both technologies |

Median 1494 ms, interpolated p95 1783 ms, max 1829 ms. Three of five under 1500 ms. Time to visible answer on successful turns was 2.09–2.57 seconds. The Hindi question also hit the output limit on a generation-only retry. After a more explicit concise Hindi instruction it answered correctly with a citation in a fresh chat without Jev, but first visible text took 6149 ms. A fresh chat changes the conditions. This does not establish a reliable fix.

Admission includes acquiring a connection, ownership/session validation, writing the user turn, reading prior history and committing. Memory inside the graph was near zero because that work was already paid for. On the slowest turn, 661 ms admission + max(360 ms Jev, max(659 ms dense, 653 ms sparse) + 1 ms fusion + 495 ms reranking) + 4 ms expansion + about 9 ms other work = 1829 ms. Remote verification is included in sparse search. Expansion took 3–4 ms with cached verified payloads and 203 ms when another Qdrant fetch was needed.

## Overlapping support reads with reranking

After the five live checks I added SEARCH_PREFETCH_SUPPORT (default true). While the CPU ranks the fused results, the optional prefetch uses local relationship postings from at most eight candidates, and at most one Qdrant read of 32 IDs. It shares the existing per-turn verification cache. The task is cancelled when ranking finishes and has a 550 ms timeout. A failed or incomplete prefetch leaves the normal authoritative lookup in place. Anchor and relationship selection still happen after the intent join. No extra data enters the model prompt on the strength of prefetch alone.

A first warm replay with overlap enabled measured 929, 1113, 1023, 1080 and 1174 ms. The service network was faster than in the earlier live run. The following separate paired run used the same machine, pilot, questions and disposable database procedure with Jev and text generation disabled. The measured interval includes real remote PostgreSQL admission, hybrid retrieval, reranking, context expansion and prompt preparation.

| Read policy | Five warm pre-generation times in ms | Median | p95 | Expansion ms |
|---|---|---:|---:|---|
| Sequential | 1085, 1445, 1223, 1025, 1359 | 1223 | 1428 | 162, 163, 5, 4, 194 |
| Overlapped | 945, 1196, 1073, 1185, 1172 | 1172 | 1194 | 5, 4, 3, 4, 3 |

All five pairs had identical serialized evidence hashes and contained the expected excerpts. The median of per-question savings was 150 ms. One question slowed by 160 ms. The paired test is small, ran sequentially in one order, and used the fallback intent policy. It cannot establish a full-corpus or live-provider latency guarantee. Prefetch can increase database traffic when the final answer needs no extra point. Set SEARCH_PREFETCH_SUPPORT=false to disable it under load.

Run the paired comparison in a fresh PowerShell window from the backend root. Neither branch spends provider credits.

~~~powershell
$env:SETU_CORPUS="pilot-v6"
uv run python scripts/live_workflow_probe.py --remote-db --compare-prefetch
~~~

## Acquisition and reproduction

Of 480 failed jobs in the original catalog, 332 recorded DNS resolution failures, 176 on the main institute host. Retrying eight short institute URLs through the robots-aware fetcher returned non-empty HTML for all eight. This measures reachability, not useful extracted content. The new full crawl performs one additional transient-only pass. It does not bypass robots exclusions, retry permanent 404s or count a blocked page as knowledge. The parser collapses repeated merged-cell display values and preserves columns in locator metadata.

Run in the backend root. The comparison requires the local default snapshot and weights. The last command uses a temporary remote PostgreSQL schema and the pilot for a no-generation timing run.

~~~powershell
uv run python -X utf8 scripts/parser_audit.py --compare
uv run python -X utf8 scripts/parser_audit.py --diagnose
$env:SETU_CORPUS="pilot-v6"
uv run python scripts/live_workflow_probe.py --remote-db
~~~

Add --live only to intentionally send the five public test questions to paid Jev and use OpenRouter. For interactive testing in this same PowerShell window, run uv run python scripts/workflow_check.py --allow-remote. Your test questions are saved and sent to the configured services. Close the shell to return to the previous profile. Do not ingest the full manifest into pilot-v6. Use the separate [v6 preview instructions](PARSER_AUDIT.md) if proceeding.
