"""
Fine-tune the MiniLM (Sentence-BERT) encoder end-to-end for answer scoring.

Architecture (Siamese / SBERT regression):
    u = BERT(reference), v = BERT(student)        (mean pooling)
    score = sigmoid(MLP([u, v, |u - v|, u * v, cos(u, v)]))

Evaluation: 5-fold GroupKFold by question, the encoder is fine-tuned from scratch
inside each fold, so test questions are never seen. The out-of-fold predictions
are then blended with the feature-based model from train_scorer.py.
Finally the model is trained on all data and exported to ONNX for the backend.

    python ml/scoring/finetune_bert.py --epochs 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from tokenizers import Tokenizer
from transformers import BertModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scoring"))
from train_scorer import load_data, metrics, ocr_noise  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "2")))
TORCH_DIR = ROOT / "models" / "minilm_torch"
MAX_LEN = 128


class SiameseScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(TORCH_DIR, add_pooling_layer=False)
        self.head = nn.Sequential(nn.Linear(384 * 4 + 1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def embed(self, ids, mask):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)

    def forward(self, ids_a, mask_a, ids_b, mask_b):
        u, v = self.embed(ids_a, mask_a), self.embed(ids_b, mask_b)
        cos = nn.functional.cosine_similarity(u, v).unsqueeze(-1)
        return torch.sigmoid(self.head(torch.cat([u, v, (u - v).abs(), u * v, cos], -1))).squeeze(-1)


def tokenizer() -> Tokenizer:
    tok = Tokenizer.from_file(str(TORCH_DIR / "tokenizer.json"))
    tok.enable_truncation(MAX_LEN)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    return tok


def batchify(tok, texts):
    enc = tok.encode_batch(texts)
    return torch.tensor([e.ids for e in enc]), torch.tensor([e.attention_mask for e in enc])


def train_model(refs, studs, ys, epochs, seed=0, log=""):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    tok, model = tokenizer(), SiameseScorer()
    opt = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": 3e-5},
                             {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    bs, n = 16, len(ys)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-5, 1e-3], total_steps=steps, pct_start=0.1)
    rng = random.Random(seed)
    for ep in range(epochs):
        model.train(); order = np.random.permutation(n); tot = 0; t0 = time.time()
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            stud = [ocr_noise(studs[i], rng.uniform(0.02, 0.08), rng) if rng.random() < 0.5 else studs[i] for i in idx]
            a, b = batchify(tok, [refs[i] for i in idx]), batchify(tok, stud)
            loss = nn.functional.mse_loss(model(*a, *b), torch.tensor(ys[idx], dtype=torch.float32))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item() * len(idx)
        print(f"  {log} epoch {ep + 1}: mse {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model.eval(), tok


@torch.no_grad()
def predict(model, tok, refs, studs):
    out = []
    for s in range(0, len(refs), 64):
        a, b = batchify(tok, refs[s:s + 64]), batchify(tok, studs[s:s + 64])
        out.append(model(*a, *b).numpy())
    return np.concatenate(out)


def export_onnx(model, path: Path):
    model.eval()
    ids = torch.ones(1, 12, dtype=torch.long); mask = torch.ones(1, 12, dtype=torch.long)
    dyn = {0: "batch", 1: "seq"}
    torch.onnx.export(model, (ids, mask, ids, mask), str(path), dynamo=False,
                      input_names=["ref_ids", "ref_mask", "stu_ids", "stu_mask"], output_names=["score"],
                      dynamic_axes={"ref_ids": dyn, "ref_mask": dyn, "stu_ids": dyn, "stu_mask": dyn, "score": {0: "batch"}},
                      opset_version=17)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--skip-cv", action="store_true")
    a = ap.parse_args()
    df = load_data()
    refs, studs, y = df.reference.tolist(), df.student.tolist(), df.score.values.astype(np.float32)
    mm, groups = df.max_marks.values, df.qid.values
    rng = random.Random(11)
    noisy = [ocr_noise(s, rng.uniform(0.03, 0.10), rng) for s in studs]
    res_path = ROOT / "ml" / "results" / "scoring_metrics.json"
    report = json.loads(res_path.read_text())

    if not a.skip_cv:
        oof, oofn = np.zeros(len(y)), np.zeros(len(y))
        for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(refs, y, groups), 1):
            model, tok = train_model([refs[i] for i in tr], [studs[i] for i in tr], y[tr], a.epochs, log=f"fold {k}")
            oof[te] = predict(model, tok, [refs[i] for i in te], [studs[i] for i in te])
            oofn[te] = predict(model, tok, [refs[i] for i in te], [noisy[i] for i in te])
            print(f"fold {k} pearson {metrics(y[te], oof[te], mm[te])['pearson']:.3f}", flush=True)
        feat_oof = np.load(ROOT / "ml" / "results" / "scoring_oof_predictions.npy")[1]
        best_w, best_r = 1.0, -1
        for w in np.linspace(0, 1, 11):  # blend weight picked on OOF predictions
            r = metrics(y, w * oof + (1 - w) * feat_oof, mm)["pearson"]
            if r > best_r:
                best_w, best_r = float(w), r
        blend = best_w * oof + (1 - best_w) * feat_oof
        report["models"]["finetuned_minilm"] = {"clean": metrics(y, oof, mm), "ocr_noise": metrics(y, oofn, mm)}
        report["models"]["ensemble"] = {"clean": metrics(y, blend, mm), "blend_weight_finetuned": best_w}
        report["best_per_dataset_ensemble"] = {ds: metrics(y[df.dataset == ds], blend[df.dataset == ds], mm[df.dataset == ds])
                                               for ds in ["mohler", "digiklausur"]}
        report["final_model"] = "ensemble"
        np.save(ROOT / "ml" / "results" / "scoring_oof_ensemble.npy", np.stack([y, blend, mm, oof, feat_oof]))
        res_path.write_text(json.dumps(report, indent=2))
        print(json.dumps({"finetuned": report["models"]["finetuned_minilm"]["clean"],
                          "ensemble": report["models"]["ensemble"]}, indent=2))

    model, tok = train_model(refs, studs, y, a.epochs, log="final")
    export_onnx(model, ROOT / "models" / "minilm_scorer.onnx")
    bundle = joblib.load(ROOT / "models" / "answer_scorer.joblib")
    bundle["blend_weight_finetuned"] = report["models"].get("ensemble", {}).get("blend_weight_finetuned", 0.5)
    joblib.dump(bundle, ROOT / "models" / "answer_scorer.joblib")
    print("exported models/minilm_scorer.onnx")


if __name__ == "__main__":
    main()
