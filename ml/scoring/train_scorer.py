"""
Train the answer-scoring model.

Data
  * Mohler / Texas ASAG dataset: 2,442 student answers to 80+ computer-science
    questions, graded 0-5 by two human graders (average used).
  * DigiKlausur ASAG dataset: 646 answers to 17 neural-network exam questions,
    graded 0 / 1 / 2.
Scores are normalised to 0-1 so both datasets can train one model.

Evaluation uses GroupKFold over questions: every test fold contains only questions
the model has never seen, which is how the system is used in practice.

    python ml/scoring/train_scorer.py
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.core.features import FEATURE_NAMES, extract_features  # noqa: E402
from app.core.semantic import SentenceEncoder  # noqa: E402

RAW = ROOT / "ml" / "data" / "raw"
PROC = ROOT / "ml" / "data" / "processed"
RES = ROOT / "ml" / "results"


def clean(t) -> str:
    t = re.sub(r"<[^>]+>", " ", str(t) if isinstance(t, str) else "")
    return re.sub(r"\s+", " ", t).strip()


def load_data() -> pd.DataFrame:
    m = pd.read_csv(RAW / "mohler_answers.csv", encoding="latin1")
    m = pd.DataFrame({"dataset": "mohler", "qid": "m" + m["number"].astype(str), "question": m["Questions"].map(clean),
                      "reference": m["Answers"].map(clean), "student": m["Texts"].map(clean),
                      "score": m["Score"] / 5.0, "max_marks": 5.0})
    d = pd.read_csv(RAW / "digiklausur_answers.csv")
    d = pd.DataFrame({"dataset": "digiklausur", "qid": "d" + d["question_id"].astype(str),
                      "question": d["question"].map(clean), "reference": d["ref_answer"].map(clean),
                      "student": d["student_answer"].map(clean), "score": d["grades_round"] / 2.0, "max_marks": 2.0})
    df = pd.concat([m, d], ignore_index=True)
    df = df[df.reference.str.len() > 0].reset_index(drop=True)
    return df


def ocr_noise(text: str, rate: float, rng: random.Random) -> str:
    """Simulate handwriting-recognition errors: substitutions, deletions, merges."""
    confus = {"a": "o", "o": "a", "e": "c", "c": "e", "i": "l", "l": "i", "n": "m", "m": "n", "u": "v",
              "v": "u", "r": "n", "h": "b", "t": "f", "s": "5", "g": "q", "1": "l", "0": "o", "d": "cl"}
    out = []
    for ch in text:
        r = rng.random()
        if r < rate * 0.6 and ch.lower() in confus:
            out.append(confus[ch.lower()])
        elif r < rate * 0.8:
            continue
        elif r < rate * 0.9 and ch == " ":
            continue
        else:
            out.append(ch)
    return "".join(out)


def featurize(enc, df: pd.DataFrame, cache: Path) -> np.ndarray:
    if cache.exists():
        X = np.load(cache)
        if X.shape == (len(df), len(FEATURE_NAMES)):
            return X
    t0 = time.time()
    X = np.stack([extract_features(enc, q, r, s) for q, r, s in zip(df.question, df.reference, df.student)])
    np.save(cache, X)
    print(f"  features for {len(df)} answers in {time.time() - t0:.0f}s")
    return X


def bands(y: np.ndarray) -> np.ndarray:
    """0 = incorrect (<40%), 1 = partially correct, 2 = correct (>=80%)."""
    return np.digitize(y, [0.4, 0.8])


def metrics(y: np.ndarray, p: np.ndarray, max_marks: np.ndarray) -> dict:
    p = np.clip(p, 0, 1)
    err_marks = np.abs(y - p) * max_marks
    return {
        "pearson": float(pearsonr(y, p)[0]),
        "spearman": float(spearmanr(y, p)[0]),
        "rmse_norm": float(np.sqrt(mean_squared_error(y, p))),
        "mae_norm": float(mean_absolute_error(y, p)),
        "within_1_mark_of_5": float(np.mean(np.abs(y - p) * 5 <= 1.0)),
        "within_20pct": float(np.mean(np.abs(y - p) <= 0.2)),
        "band_accuracy": float(np.mean(bands(y) == bands(p))),
        "band_qwk": float(cohen_kappa_score(bands(y), bands(p), weights="quadratic")),
        "mae_marks": float(err_marks.mean()),
    }


def candidates():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=4, n_jobs=2, random_state=0),
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=2000,
                                                            early_stopping=True, random_state=0)),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15,
                                                                min_samples_leaf=25, l2_regularization=1.0, random_state=0),
    }


def main():
    RES.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    df = load_data()
    print(f"{len(df)} answers, {df.qid.nunique()} questions "
          f"({(df.dataset == 'mohler').sum()} Mohler, {(df.dataset == 'digiklausur').sum()} DigiKlausur)")
    enc = SentenceEncoder(ROOT / "models" / "minilm")

    rng = random.Random(7)
    noisy = df.copy()
    noisy["student"] = [ocr_noise(s, rng.uniform(0.03, 0.10), rng) for s in df.student]
    X = featurize(enc, df, PROC / "features_clean.npy")
    Xn = featurize(enc, noisy, PROC / "features_ocr_noise.npy")
    y, groups, mm = df.score.values, df.qid.values, df.max_marks.values

    gkf = GroupKFold(n_splits=5)
    results, oof = {}, {}
    for name, model in candidates().items():
        p = np.zeros(len(df)); pn = np.zeros(len(df))
        for tr, te in gkf.split(X, y, groups):
            model.fit(np.vstack([X[tr], Xn[tr]]), np.concatenate([y[tr], y[tr]]))  # train on clean + OCR-noised
            p[te] = model.predict(X[te]); pn[te] = model.predict(Xn[te])
        results[name] = {"clean": metrics(y, p, mm), "ocr_noise": metrics(y, pn, mm)}
        oof[name] = p
        r = results[name]["clean"]
        print(f"{name:24s} pearson {r['pearson']:.3f}  rmse {r['rmse_norm']:.3f}  "
              f"band-acc {r['band_accuracy']:.3f}  ±1/5 {r['within_1_mark_of_5']:.3f}  "
              f"| OCR-noise pearson {results[name]['ocr_noise']['pearson']:.3f}")

    # baseline: raw cosine similarity mapped linearly (what a non-trained system would do)
    base = np.clip((X[:, 0] - 0.2) / 0.7, 0, 1)
    results["baseline_cosine_only"] = {"clean": metrics(y, base, mm)}

    best = max((k for k in candidates()), key=lambda k: results[k]["clean"]["pearson"])
    print(f"best model: {best}")
    per_ds = {ds: metrics(y[df.dataset == ds], oof[best][df.dataset == ds], mm[df.dataset == ds])
              for ds in ["mohler", "digiklausur"]}

    final = candidates()[best]
    final.fit(np.vstack([X, Xn]), np.concatenate([y, y]))
    imp = None
    if hasattr(final, "feature_importances_"):
        imp = dict(zip(FEATURE_NAMES, map(float, final.feature_importances_)))
    joblib.dump({"model": final, "features": FEATURE_NAMES, "name": best,
                 "cv_metrics": results[best]["clean"], "trained_on": len(df)}, ROOT / "models" / "answer_scorer.joblib")

    report = {"best_model": best, "n_answers": len(df), "n_questions": int(df.qid.nunique()),
              "cv": "5-fold GroupKFold by question (test questions unseen)", "models": results,
              "best_per_dataset": per_ds, "feature_importance": imp}
    (RES / "scoring_metrics.json").write_text(json.dumps(report, indent=2))
    np.save(RES / "scoring_oof_predictions.npy", np.stack([y, oof[best], mm]))
    print(json.dumps({"best": best, **results[best]["clean"], "per_dataset": per_ds}, indent=2))


if __name__ == "__main__":
    main()
