# System architecture

```mermaid
flowchart LR
    A[Answer script PDF / image] --> B[PDF → page images<br/>PyMuPDF, 200 dpi]
    B --> C[Pre-processing<br/>illumination fix, denoise,<br/>binarise, deskew, remove ruling]
    C --> D[Line segmentation<br/>projection profiles]
    D --> E[Handwriting recognition<br/>TrOCR · CRNN-CTC · Tesseract]
    E --> F[Text cleaning<br/>domain spell-correction,<br/>Q1/Q2 answer segmentation]
    R[Reference answers<br/>teacher · Wikipedia API · web scraping] --> G
    F --> G[Semantic analysis<br/>MiniLM Sentence-BERT embeddings,<br/>sentence alignment, key concepts]
    G --> H[Scoring model<br/>fine-tuned BERT + random forest ensemble]
    H --> I[Adaptive scoring<br/>Easy · Moderate · Strict]
    I --> J[Report generator<br/>ReportLab PDF]
    I --> K[(SQLite / PostgreSQL)]
```

## Layers (as in the project report)

| Layer | Implementation |
|---|---|
| Presentation | React + Vite single-page site (`frontend/`), served by FastAPI in production |
| Processing | `backend/app/core/preprocessing.py`, `core/ocr/segmentation.py`, `core/ocr/engine.py`, `core/text_processing.py` |
| Intelligence | `core/semantic.py` (MiniLM encoder, ONNX Runtime), `core/features.py`, `core/scoring.py` |
| Data | `backend/app/database.py` (SQLAlchemy: `exams`, `evaluations`), files in `storage/` |

## Module map (report section 9)

| Report module | Code |
|---|---|
| 9.1 Input and pre-processing | `core/preprocessing.py` – `pdf_to_pages`, `preprocess`, `estimate_skew`, `remove_rule_lines` |
| 9.2 Handwriting recognition | `core/ocr/engine.py`, `core/ocr/crnn.py`, training in `ml/ocr/` |
| 9.3 Text processing and segmentation | `core/text_processing.py` – `SpellCorrector`, `segment_answers`, `fix_marker` |
| 9.4 Reference answer module | `core/reference.py` – teacher / `from_api` / `from_scrape`, `condense` |
| 9.5 Semantic analysis | `core/semantic.py`, `core/features.py` |
| 9.6 Adaptive scoring | `core/scoring.py` – `predict_relevance`, `apply_mode`, `MODES` |
| 9.7 Report generation | `core/report.py` |

## Scoring in detail

1. **Features** (12 per answer): BERT cosine of whole answers, cosine after removing
   words copied from the question ("question demoting"), relevance to the question,
   sentence-level coverage and precision, stemmed keyword recall / precision,
   character n-gram cosine (robust to OCR misspellings), bigram overlap, length ratio.
2. **Models**: a random forest on the features, and a Siamese MiniLM fine-tuned end-to-end
   (`[u, v, |u−v|, u·v, cos]` → MLP → sigmoid). Their predictions are blended with a
   weight chosen on out-of-fold predictions. Output = predicted human grade in [0, 1].
3. **Modes** map the predicted grade *r* and concept coverage *c* to marks:

   `marks = max · min(1, (r − floor)/(full − floor))^γ · ((1 − p) + p · min(1, c/0.7))`

   | Mode | floor | full at | γ | concept penalty p | rounding |
   |---|---|---|---|---|---|
   | Easy | 0.12 | 0.80 | 0.70 | 0.00 | up to ½ mark |
   | Moderate | 0.20 | 0.90 | 1.00 | 0.10 | nearest ½ |
   | Strict | 0.32 | 0.96 | 1.45 | 0.30 | down to ½ |

   Switching modes re-uses OCR and embeddings, so it is instant.

## OCR engine choice

* **TrOCR** (`microsoft/trocr-base-handwritten`) is the most accurate on real handwriting.
  It needs ~1.3 GB of downloads from the Hugging Face Hub and is slower on CPU.
* **CRNN-CTC** (2.1 M parameters) was trained for this project; it runs offline in
  milliseconds per line. See `ml/ocr/`.
* **Tesseract 5** is a dependable fallback for neat, print-like handwriting.

Set `HAES_OCR_ENGINE=auto|crnn|trocr|tesseract` (default `auto` = CRNN → TrOCR → Tesseract), or pick the engine per script on the Evaluate page.
Pages that already contain a text layer (typed PDFs) skip OCR.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model and OCR engine status |
| GET | `/api/modes` | Evaluation modes |
| GET | `/api/model-metrics` | Training / evaluation metrics (shown on the website) |
| GET | `/api/stats` | Dashboard numbers |
| POST | `/api/exams` · GET `/api/exams[/{id}]` | Save and reuse question papers |
| POST | `/api/references/fetch` | Reference answer from `api` (Wikipedia) or `scrape` (web search) |
| POST | `/api/score-text` | Score a typed answer (no OCR) |
| POST | `/api/evaluations` | Upload a script (multipart: `file`, `mode`, `exam_id` or `questions`) |
| GET | `/api/evaluations[/{id}]` | Progress and results |
| POST | `/api/evaluations/{id}/mode/{mode}` | Re-grade instantly in another mode |
| GET | `/api/evaluations/{id}/report` | Download the PDF report |
| GET | `/api/evaluations/{id}/pages/{n}` | Cleaned page preview |
| POST | `/api/demo` | Evaluate the bundled sample script |

Interactive docs: `http://localhost:8000/docs`.
