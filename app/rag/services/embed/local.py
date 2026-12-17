from pathlib import Path

from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self):
        local = Path(__file__).resolve().parents[4] / "models/multilingual-e5-small"
        if not (local / "model.safetensors").is_file():
            raise FileNotFoundError(
                "Missing E5 weights. Run uv run python scripts/download_models.py"
            )
        self.model = SentenceTransformer(str(local), device="cpu", local_files_only=True)
        self.tokenizer = self.model.tokenizer

    def encode(self, texts):
        return self.model.encode(
            ["passage: " + s for s in texts],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    def encode_query(self, query: str) -> list[float]:
        text = "query: " + query
        if len(self.tokenizer.encode(text, verbose=False)) > self.model.max_seq_length:
            raise ValueError("Question exceeds the embedding model's token limit")
        return self.model.encode(
            text, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
