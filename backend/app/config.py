"""Central configuration. Every value can be overridden with an environment variable
prefixed HAES_ (for example HAES_OCR_ENGINE=trocr)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"HAES_{name}", default)


@dataclass
class Settings:
    root: Path = ROOT
    models_dir: Path = field(default_factory=lambda: Path(_env("MODELS_DIR", str(ROOT / "models"))))
    storage_dir: Path = field(default_factory=lambda: Path(_env("STORAGE_DIR", str(ROOT / "storage"))))
    database_url: str = _env("DATABASE_URL", "")  # empty = SQLite file inside storage_dir
    # OCR engine: "auto" tries CRNN -> TrOCR -> Tesseract; or force "crnn", "trocr", "tesseract"
    ocr_engine: str = _env("OCR_ENGINE", "auto")
    trocr_model: str = _env("TROCR_MODEL", "microsoft/trocr-base-handwritten")
    pdf_dpi: int = int(_env("PDF_DPI", "200"))
    onnx_threads: int = int(_env("ONNX_THREADS", "2"))
    max_upload_mb: int = int(_env("MAX_UPLOAD_MB", "25"))
    cors_origins: str = _env("CORS_ORIGINS", "*")

    @property
    def minilm_dir(self) -> Path:
        return self.models_dir / "minilm"

    @property
    def crnn_path(self) -> Path:
        return self.models_dir / "crnn_handwriting.pt"

    @property
    def scorer_path(self) -> Path:
        return self.models_dir / "answer_scorer.joblib"


settings = Settings()
if not settings.database_url:
    settings.database_url = f"sqlite:///{settings.storage_dir / 'haes.db'}"
for d in (settings.storage_dir, settings.storage_dir / "uploads", settings.storage_dir / "reports"):
    d.mkdir(parents=True, exist_ok=True)
