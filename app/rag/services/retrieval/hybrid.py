"""Rank fusion preserves both channels. Scores are never compared across models."""

import asyncio
import re
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..passages import heading
from .retriever import Chunk
from .terms import coverage, expanded, focus, groups, possible_keys, sound, words

ROOT = Path(__file__).resolve().parents[4] / "models" / "mmarco"


def fuse(
    dense: list[Chunk], sparse: list[Chunk], k: int, query: str = ""
) -> list[Chunk]:
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in (dense, sparse):
        seen = set()
        for pos, hit in enumerate(ranking, 1):
            if hit.id not in seen:
                chunks.setdefault(hit.id, hit)
                if hit.lexical_match:
                    chunks[hit.id] = replace(chunks[hit.id], lexical_match=True)
                scores[hit.id] = scores.get(hit.id, 0) + 1 / (60 + pos)
                seen.add(hit.id)
    result = []
    bodies = set()
    # A largely untranslated query has a weak lexical branch. Retain
    # agreement scores unchanged, but protect enough dense-only candidates.
    concepts = groups(query) if query else []
    untranslated = sum(len(g) == 1 and not g[0].isascii() for g in concepts)
    uncertain = untranslated >= 2 and untranslated * 2 >= len(concepts)
    semantic_ids = {hit.id for hit in dense}

    def priority(pid):
        return scores[pid] * (1.13 if uncertain and pid in semantic_ids else 1)

    for pid in sorted(scores, key=priority, reverse=True):
        hit = chunks[pid]
        body = (
            " ".join((hit.metadata.get("original_text") or hit.text).split()),
            tuple(hit.metadata.get("heading_path") or []),
        )
        if body not in bodies:
            result.append(replace(hit, fusion_score=scores[pid]))
            bodies.add(body)
        if len(result) == k:
            break
    return result


def scoring_view(tokenizer, concepts, body):
    """Score one query-focused window. Evidence still receives the full passage."""
    raw = tokenizer.encode(body, add_special_tokens=False)
    width = 96
    if len(raw.ids) > width:
        offsets = raw.offsets
        starts = [*range(0, len(offsets) - width, width // 4), len(offsets) - width]
        windows = [body[offsets[i][0] : offsets[i + width - 1][1]] for i in starts]
        body = max(windows, key=lambda w: focus(concepts, w))
    return body


class CrossEncoder:
    """One bounded CPU session. Only the scoring view has a pair length limit."""

    def __init__(self):
        self.session = None
        self.lock = threading.Lock()
        self.slot = asyncio.Semaphore(1)

    def _load(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.query_tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128, strategy="only_second")
        self.pad_id = self.tokenizer.token_to_id("<pad>") or 0
        self.session = ort.InferenceSession(
            str(ROOT / "onnx/model_quint8_avx2.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def _rank(self, query: str, hits: list[Chunk], n: int) -> list[Chunk]:
        with self.lock:
            if self.session is None:
                self._load()
            if self.session is None:
                raise RuntimeError("Reranker failed to initialize")
            # Leave room for the passage, even for long multilingual transcripts.
            concepts = groups(query)
            query = expanded(query)
            encoded = self.query_tokenizer.encode(query, add_special_tokens=False)
            if len(encoded.ids) > 48:
                # Preserve the beginning and the final correction/modifier.
                query = self.query_tokenizer.decode(
                    encoded.ids[:24] + encoded.ids[-24:]
                )
            views = []
            bodies = []
            for h in hits:
                body = h.metadata.get("original_text") or h.text
                label = heading(
                    h.metadata.get("title"), h.metadata.get("heading_path") or []
                )
                passage = scoring_view(self.query_tokenizer, concepts, body)
                bodies.append(passage)
                views.append((query, " ".join(label.split()[:7])[:70] + "\n" + passage))
            # Pad only to the longest encoded pair in each microbatch.
            pairs = self.tokenizer.encode_batch(views)
            order = sorted(range(len(views)), key=lambda i: len(pairs[i].ids))
            scores = np.empty(len(views))
            for offset in range(0, len(order), 4):
                batch = order[offset : offset + 4]
                encodings = [pairs[i] for i in batch]
                width = max(len(e.ids) for e in encodings)
                for item in encodings:
                    item.pad(width, pad_id=self.pad_id, pad_token="<pad>")
                fields = {
                    "input_ids": "ids",
                    "attention_mask": "attention_mask",
                    "token_type_ids": "type_ids",
                }
                inputs = {
                    item.name: np.asarray(
                        [getattr(t, fields[item.name]) for t in encodings],
                        dtype=np.int64,
                    )
                    for item in self.session.get_inputs()
                }
                values = self.session.run(None, inputs)[0].reshape(-1)
                scores[batch] = values
            if not np.isfinite(scores).all():
                raise ValueError("Invalid reranker output")
            results = []
            for h, logit, body in zip(hits, scores, bodies, strict=True):
                overlap = coverage(concepts, body) / len(concepts) if concepts else 0.0
                # Ranking signal only, not a probability of correctness. The raw
                # cross-encoder logit can saturate even on topic-adjacent text.
                semantic = 1 / (1 + np.exp(-np.clip(logit, -40, 40) / 2))
                signal = semantic * (0.42 + 0.36 * overlap) + 0.22 * overlap**2
                # Distinguish a record containing concrete identifiers from a
                # general overview using the same vocabulary. Never add support
                # for a heading or phonetic collision alone.
                section = " ".join(h.metadata.get("heading_path") or [])
                matched = coverage(concepts, section + " " + body)
                if re.search("[ऀ-ॿ]", query):
                    sounds = {
                        sound(v)
                        for t in words(section + " " + body).split()
                        if t.isascii()
                        for v in (t, t.replace("ch", "k"))
                    }
                    matched += sum(
                        1
                        for g in concepts
                        if len(g) == 1
                        and re.search("[ऀ-ॿ]", g[0])
                        and len(sound(g[0])) >= 3
                        and not sounds.isdisjoint(possible_keys(g[0]))
                        and not coverage([g], section + " " + body)
                    )
                fraction = min(1, matched / max(1, len(concepts)))
                if matched >= 2 and fraction > overlap:
                    signal += 0.18 * (fraction - overlap)
                if (
                    matched >= 2
                    and fraction >= 0.5
                    and re.search(
                        r"\b(?:[A-Za-z]{1,8}-?|[A-Z]{2,8} )\d{2,}[A-Za-z]?\b", body
                    )
                ):
                    signal += 0.16 * fraction
                for ref in re.findall(r"(?<!\w)\d+(?:\.\d+){1,4}(?!\w)", query)[:3]:
                    if re.search(r"(?<![\w.])" + re.escape(ref) + r"(?!\d|\.\d)", body):
                        signal += 0.22
                        break
                # Preserve agreement across retrieval channels without bypassing
                # semantic support. Two-channel RRF exceeds the single-branch ceiling.
                if h.fusion_score and h.fusion_score > 1 / 61 and matched:
                    consensus = max(
                        0, min(1, (h.fusion_score - 2 / 80) / (2 / 61 - 2 / 80))
                    )
                    signal *= 1 + 0.15 * consensus
                # A populated record is more useful than a heading-only match.
                if (
                    h.metadata.get("kind") == "table"
                    and matched >= 2
                    and fraction >= 0.5
                ):
                    signal += 0.06 * fraction
                # Reward the requested field only when the record actually has a
                # populated value and the topic matches outside the field itself.
                email = bool(
                    re.search(
                        r"[\w.+-]+(?:@|\[at\]|\(at\))[\w.-]+\.\w+", body, re.IGNORECASE
                    )
                )
                if email and matched >= 2 and fraction >= 0.5:
                    if any(g[0] in {"email", "contact"} for g in concepts):
                        signal += 0.13 * fraction
                    elif "contact" in words(section).split():
                        signal += 0.07 * fraction
                if matched >= 2 and len(concepts) >= 3 and fraction >= 0.6:
                    # Prefer a passage whose section names several query concepts.
                    heading_share = coverage(concepts, section) / len(concepts)
                    signal += 0.23 * heading_share * fraction
                    # Require independent body evidence before rewarding a
                    # highly specific localized section over a general overview.
                    if heading_share >= 0.75 and overlap >= 0.5:
                        signal += 0.18 * fraction
                signal = min(1.0, signal)
                lines = [line.strip() for line in body.splitlines() if line.strip()]
                empty_fields = sum(line.endswith(":") for line in lines)
                if (empty_fields and len(body.split()) <= 4) or (
                    empty_fields >= 3 and empty_fields * 3 >= len(lines)
                ):
                    # Empty forms often repeat the exact field names being asked for.
                    signal *= 0.25
                results.append(
                    replace(h, rerank_score=float(logit), relevance=float(signal))
                )
            return sorted(results, key=lambda h: h.relevance or 0.0, reverse=True)[:n]

    async def rank(self, query: str, hits: list[Chunk], n: int) -> list[Chunk]:
        if not hits:
            return []
        async with self.slot:
            return await asyncio.to_thread(self._rank, query, hits, n)
