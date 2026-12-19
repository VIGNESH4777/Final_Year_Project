# Datasets

| File | Source | Size | Licence / terms |
|---|---|---|---|
| `raw/mohler_answers.csv`, `raw/mohler_questions.csv` | Mohler, Bunescu & Mihalcea (2011), *Learning to grade short answer questions using semantic similarity measures and dependency graph alignments*, ACL. Copy from [ameyaranadee/automatic-short-answer-grading](https://github.com/ameyaranadee/automatic-short-answer-grading) | 2,442 answers, 80+ CS questions, scores 0–5 (mean of two graders) | Research use |
| `raw/digiklausur_answers.csv` | [DigiKlausur/ASAG-Dataset](https://github.com/DigiKlausur/ASAG-Dataset), Hochschule Bonn-Rhein-Sieg neural-networks exam | 646 answers, 17 questions, scores 0/1/2 | See source repository |
| `raw/text_corpus.txt` | Text corpus shipped with [SimpleHTR](https://github.com/githubharald/SimpleHTR) (IAM-derived sentences), used only as word source for synthetic handwriting | 590 KB | MIT |
| `../ocr/fonts/*.ttf` | 58 handwriting fonts from [Google Fonts](https://github.com/google/fonts) | | SIL OFL 1.1 / Apache 2.0 |

`processed/` is created by the training scripts and is not committed
(the synthetic OCR set is ~900 MB; regenerate it with `python ml/ocr/synth.py`).
