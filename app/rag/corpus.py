"""Keep revision-specific chunks, acknowledgements and local indexes together."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Corpus(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")
    SETU_CORPUS: Literal[
        "default", "compact-v5", "structured-v6", "pilot-v6", "structured-v7"
    ] = "default"

    @property
    def compact(self) -> bool:
        return self.SETU_CORPUS != "default"

    @property
    def structured(self) -> bool:
        return self.SETU_CORPUS in {"structured-v6", "pilot-v6", "structured-v7"}

    @property
    def curated(self) -> bool:
        return self.SETU_CORPUS == "structured-v7"

    @property
    def collection(self) -> str:
        if self.curated:
            return "setu_campus_structured_v7"
        if self.SETU_CORPUS == "pilot-v6":
            return "setu_campus_pilot_v6"
        if self.structured:
            return "setu_campus_structured_v6"
        return "setu_campus_compact_v5" if self.compact else "setu_campus_v1"

    @property
    def directory(self) -> Path:
        data = ROOT / "data"
        return data / self.SETU_CORPUS if self.compact else data

    def check_catalog(self, db, *, initialize=False):
        """Legacy acknowledgements belong exclusively to the original collection."""
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_profile'"
        ).fetchone()
        if exists:
            profile = db.execute("SELECT name FROM corpus_profile").fetchone()
            if profile != (self.SETU_CORPUS,):
                raise ValueError("The catalog belongs to a different SETU_CORPUS")
        elif self.compact:
            if not initialize or any(
                db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                for table in ("jobs", "evidence", "uploaded")
            ):
                raise ValueError(
                    f"Use a fresh catalog for {self.SETU_CORPUS}, separate from the original data"
                )
            with db:
                db.execute("CREATE TABLE corpus_profile(name TEXT PRIMARY KEY)")
                db.execute("INSERT INTO corpus_profile VALUES (?)", (self.SETU_CORPUS,))


corpus = Corpus()
