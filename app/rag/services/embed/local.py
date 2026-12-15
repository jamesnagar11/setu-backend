from pathlib import Path

from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"


class Embedder:
    def __init__(self):
        local = Path(__file__).resolve().parents[4] / "models/multilingual-e5-small"
        if (local / "model.safetensors").exists():
            self.model = SentenceTransformer(
                str(local), device="cpu", local_files_only=True
            )
        else:
            self.model = SentenceTransformer(
                MODEL, revision="614241f622f53c4eeff9890bdc4f31cfecc418b3", device="cpu"
            )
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
