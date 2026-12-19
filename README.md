# Intelligent Handwritten Answer Script Evaluation System
### using OCR, BERT and Adaptive Scoring

Final year project, Department of Computer Science and Engineering, 2026–27
**Team Hackstreak:** Thilak S, Udaya Kumar G K, Vishaal S, Vignesh D S · **Mentor:** Satheesh Leo

Upload a scanned handwritten answer script (PDF). The system reads the handwriting,
splits it into question-wise answers, compares the *meaning* of each answer with a
reference answer using BERT, and awards marks in **Easy**, **Moderate** or **Strict**
mode, with feedback and a downloadable PDF report. The web app is called *Scriptwise*.

![Scoring figures](docs/figures/scoring_models.png)

---

## Results

All numbers below come from `ml/results/*.json` and are reproduced by the training scripts.

**Answer scoring** – 3,088 human-graded student answers (Mohler/Texas ASAG + DigiKlausur),
5-fold cross-validation **grouped by question**, so every test question is unseen.

| Model | Pearson r | Within 1 mark (of 5) | Grade-band accuracy | Band QWK | MAE (marks) |
|---|---|---|---|---|---|
| **Ensemble (final): fine-tuned BERT + random forest** | 0.592 | 71.4% | 70.7% | 0.489 | 0.65 |
| Fine-tuned MiniLM (Siamese BERT regressor) | 0.559 | 69.0% | 68.0% | 0.454 | 0.66 |
| Random forest on 12 BERT + lexical features | 0.535 | 68.8% | 67.2% | 0.412 | 0.69 |
| Gradient boosting | 0.531 | 68.7% | 66.9% | 0.407 | 0.68 |
| MLP | 0.524 | 68.3% | 66.5% | 0.407 | 0.69 |
| Ridge regression | 0.520 | 66.6% | 65.8% | 0.407 | 0.68 |
| Baseline: plain BERT cosine similarity | 0.376 | 36.1% | 35.4% | 0.192 | 1.43 |

Per dataset (ensemble): Mohler r = 0.505, DigiKlausur r = 0.650. Bands: incorrect (<40%), partial, correct (≥80%). Training also uses copies of every answer with simulated OCR errors, so scores stay stable when recognition is imperfect.

**Handwriting recognition (CRNN-CTC)** – trained on 100,000 synthetic handwritten lines
rendered in 50 handwriting fonts with scan distortions; tested on 6,000 lines in **8 handwriting
styles never seen in training**.

| Test set | Character error rate | Word error rate | Lines read perfectly |
|---|---|---|---|
| Seen handwriting styles (5,000 lines) | 1.10% | 4.53% | 92.4% |
| **Unseen handwriting styles** (6,000 lines) | **1.00%** | **4.70%** | **91.3%** |

Synthetic data is cleaner than real scans; on very untidy real handwriting choose the TrOCR engine.

**End-to-end** on the two bundled sample scripts (unseen handwriting fonts):

| Script | Handwriting font (unseen) | Answer text error after correction | Easy | Moderate | Strict | Time |
|---|---|---|---|---|---|---|
| `sample_answer_script.pdf` | Kalam | 0.0% characters | 19.5/20 | 17/20 | 12.5/20 | ~5 s |
| `sample_answer_script_2.pdf` | Indie Flower | 3.0% characters | 18.5/20 | 13.5/20 | 7.5/20 | ~5 s |

Script 1 is a strong student; script 2 has a conceptually wrong Q1 ("overfitting = model too simple"), which every mode penalises.

| Figure | |
|---|---|
| ![](docs/figures/scoring_scatter.png) | ![](docs/figures/scoring_confusion.png) |
| ![](docs/figures/ocr_training.png) | |

---

## How it works

```
Answer script (PDF) → page images → pre-processing → line segmentation → OCR
 → spelling correction + Q1/Q2 segmentation → BERT embeddings ← reference answers (teacher / API / web)
 → trained scoring model → adaptive scoring (Easy / Moderate / Strict) → PDF report
```

| Step | What happens | Code |
|---|---|---|
| 1 | Upload PDF / image, choose mode | `frontend/`, `routers/evaluations.py` |
| 2 | PDF → 200 dpi grayscale pages | `core/preprocessing.py` |
| 3 | Illumination correction, denoising, adaptive binarisation, deskew, ruled-line removal | `core/preprocessing.py` |
| 4 | Line segmentation + handwriting recognition (TrOCR / our CRNN / Tesseract) | `core/ocr/` |
| 5 | Domain-aware spelling correction, OCR-tolerant `Q1.` / `Ans 2` marker detection | `core/text_processing.py` |
| 6 | Reference answers: teacher, Wikipedia API, web search + scraping | `core/reference.py` |
| 7 | MiniLM Sentence-BERT embeddings (ONNX Runtime, CPU) | `core/semantic.py` |
| 8 | Similarity, sentence coverage, key-concept coverage + 9 more features | `core/features.py` |
| 9 | Trained ensemble predicts the human grade; mode maps it to marks | `core/scoring.py` |
| 10 | PDF report with chart, question-wise marks and feedback | `core/report.py` |

Full details, formulas and the API list: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Evaluation modes

| Mode | Behaviour |
|---|---|
| **Easy** | Low threshold, generous partial credit, rounds up to the next ½ mark |
| **Moderate** | Marks follow the predicted human grade, rounds to nearest ½ mark |
| **Strict** | High threshold, missing key concepts cost up to 30 %, rounds down |

Modes can be switched on the result page instantly; OCR is not repeated.

---

## Project structure

```
Final_Year_Project/
├── backend/                  FastAPI application
│   ├── app/
│   │   ├── main.py           API + serves the built website
│   │   ├── config.py         settings (env vars prefixed HAES_)
│   │   ├── database.py       SQLAlchemy models (SQLite / PostgreSQL)
│   │   ├── schemas.py
│   │   ├── routers/          exams, evaluations, system endpoints
│   │   └── core/             the pipeline
│   │       ├── preprocessing.py   ocr/  text_processing.py  reference.py
│   │       ├── semantic.py   features.py   scoring.py   report.py   pipeline.py
│   └── tests/                pytest suite (unit + end-to-end)
├── frontend/                 React + Vite website (dist/ is pre-built)
├── ml/
│   ├── ocr/                  synth.py (dataset), train_crnn.py, fonts/
│   ├── scoring/              train_scorer.py, finetune_bert.py, onnx_to_torch.py
│   ├── data/raw/             grading datasets (see ml/data/README.md)
│   ├── results/              metrics JSON
│   └── make_figures.py
├── models/                   trained models (CRNN, scorer, fine-tuned BERT); MiniLM is downloaded
├── samples/                  sample handwritten scripts + exam definition
├── scripts/                  download_models.py, make_sample_script.py, evaluate_cli.py
└── docs/                     project report, architecture, figures
```

---

## Setup and run

Requirements: Python 3.10+, Node 18+ (only to rebuild the website). Works on Windows, macOS and Linux, CPU only.

```bash
git clone https://github.com/VIGNESH4777/Final_Year_Project.git
cd Final_Year_Project
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py      # MiniLM encoder, ~90 MB, checksum-verified

cd backend
uvicorn app.main:app --port 8000
```

Open **http://localhost:8000** for the website and **http://localhost:8000/docs** for the API.
Click *Mark the sample script* on the home page for a full demo.

Optional:

* **Tesseract** (`sudo apt install tesseract-ocr`, or the Windows installer from UB Mannheim) adds a third OCR engine.
* **TrOCR**: choose *TrOCR* on the Evaluate page (or `HAES_OCR_ENGINE=trocr`); with `transformers` installed and
  internet access it downloads `microsoft/trocr-base-handwritten` (~1.3 GB) on first use. Best for untidy real handwriting.
* **PostgreSQL**: `HAES_DATABASE_URL=postgresql+psycopg://user:pass@host/db`.
* **Docker**: `docker build -t scriptwise . && docker run -p 8000:8000 scriptwise`.

Website development with hot reload:

```bash
cd frontend && npm install && npm run dev     # http://localhost:5173, proxies /api to :8000
npm run build                                  # rebuilds frontend/dist used by FastAPI
```

Command line, without the web server:

```bash
python scripts/evaluate_cli.py samples/sample_answer_script.pdf samples/sample_exam.json --mode strict
```

Tests:

```bash
cd backend && python -m pytest -q
```

---

## Reproducing the models

```bash
pip install -r requirements-train.txt

# 1. Answer scoring
python ml/scoring/train_scorer.py        # features + 4 models, grouped CV, saves models/answer_scorer.joblib
python ml/scoring/onnx_to_torch.py       # rebuild PyTorch MiniLM weights from the ONNX export
python ml/scoring/finetune_bert.py       # fine-tune MiniLM per fold, ensemble, export models/minilm_scorer.onnx

# 2. Handwriting recognition
python ml/ocr/synth.py                   # 100k synthetic handwritten lines (~2 min)
python ml/ocr/train_crnn.py --epochs 5   # ~1.5 h on a 2-core CPU, saves models/crnn_handwriting.pt

python ml/make_figures.py                # docs/figures/*.png
```

---

## Datasets and licences

* **Mohler / Texas ASAG** (Mohler et al., ACL 2011) and **DigiKlausur ASAG** – human-graded short answers, research use.
* **Handwriting fonts** – 58 fonts from Google Fonts (SIL OFL 1.1 / Apache 2.0), used to render synthetic training data.
* **all-MiniLM-L6-v2** – Sentence-Transformers, Apache 2.0.
* Website fonts Bricolage Grotesque and Kalam – SIL OFL 1.1, self-hosted in `frontend/public/fonts/`.

Details: [ml/data/README.md](ml/data/README.md).

## Limitations

* The CRNN is trained on synthetic handwriting; on very untidy real handwriting TrOCR is more accurate.
  Fine-tuning the CRNN on IAM or on scanned scripts from your own college is the natural next step.
* Scores are approximate: a fluent answer on the right topic that states a wrong fact can still receive
  partial credit. The system is an assistant; the teacher should review the final marks.
* Diagrams, equations and code are not evaluated; English only.

## Future enhancements

Regional-language support, diagram and equation evaluation, a teacher feedback loop that learns from
manual corrections, plagiarism checks between students, LMS integration and class analytics.

## Licence

MIT – see [LICENSE](LICENSE).
