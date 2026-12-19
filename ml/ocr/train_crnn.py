"""
Train the CRNN handwriting recogniser on the synthetic dataset made by synth.py.

    python ml/ocr/train_crnn.py --epochs 12

Writes models/crnn_handwriting.pt and ml/results/ocr_metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.core.ocr.crnn import CRNN, encode, greedy_decode  # noqa: E402

DATA = ROOT / "ml" / "data" / "processed" / "ocr"
torch.set_num_threads(2)


class LineSet(Dataset):
    def __init__(self, split: str, augment: bool = False):
        self.x = np.load(DATA / f"{split}_images.npy", mmap_mode="r")
        self.y = json.loads((DATA / f"{split}_labels.json").read_text())
        self.augment = augment
        # content width of each line (images are right-padded with flat paper colour)
        w = []
        for s in range(0, len(self.y), 5000):
            x = np.asarray(self.x[s:s + 5000])
            fill = x[:, :, -1:].astype(np.int16)
            cols = (np.abs(x.astype(np.int16) - fill) > 25).any(1)
            w.extend(np.where(cols.any(1), x.shape[2] - np.argmax(cols[:, ::-1], 1), 8))
        self.widths = np.minimum(np.array(w) + 6, x.shape[2])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = np.asarray(self.x[i], dtype=np.float32) / 255.0
        if self.augment:  # cheap on-the-fly jitter: contrast + horizontal shift
            img = np.clip((img - 0.5) * np.random.uniform(0.8, 1.2) + 0.5 + np.random.uniform(-0.08, 0.08), 0, 1)
            s = np.random.randint(0, 6)
            if s:
                img = np.concatenate([np.full((32, s), img[:, -1:].mean(), np.float32), img[:, :-s]], 1)
        return torch.from_numpy(1.0 - img)[None], self.y[i], int(self.widths[i])  # invert: ink = high values


class BucketSampler(torch.utils.data.Sampler):
    """Batches of lines with similar width, so little compute is spent on padding."""
    def __init__(self, widths, batch_size):
        self.w, self.bs = widths, batch_size

    def __iter__(self):
        idx = np.random.permutation(len(self.w))
        chunks = [idx[i:i + self.bs * 50] for i in range(0, len(idx), self.bs * 50)]
        batches = []
        for c in chunks:
            c = c[np.argsort(self.w[c])]
            batches += [c[i:i + self.bs] for i in range(0, len(c) - self.bs + 1, self.bs)]
        np.random.shuffle(batches)
        return iter([b.tolist() for b in batches])

    def __len__(self):
        return len(self.w) // self.bs


def collate(batch):
    width = max(b[2] for b in batch)
    width = min(256, int(np.ceil(width / 16) * 16))
    imgs = torch.stack([b[0][:, :, :width] for b in batch])
    targets = [torch.tensor(encode(b[1]), dtype=torch.long) for b in batch]
    lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return imgs, torch.cat(targets), lengths, [b[1] for b in batch]


def levenshtein(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def evaluate(model, loader, limit=None):
    model.eval()
    ce = cn = we = wn = exact = n = 0
    with torch.no_grad():
        for imgs, _, _, texts in loader:
            for (pred, _), gt in zip(greedy_decode(model(imgs)), texts):
                ce += levenshtein(pred, gt); cn += len(gt)
                we += levenshtein(pred.split(), gt.split()); wn += len(gt.split())
                exact += pred == gt; n += 1
            if limit and n >= limit:
                break
    return {"cer": ce / max(cn, 1), "wer": we / max(wn, 1), "line_accuracy": exact / max(n, 1), "samples": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    a = ap.parse_args()

    tr_set, va_set, te_set = LineSet("train", True), LineSet("val"), LineSet("test")
    print(f"mean line width {tr_set.widths.mean():.0f}px of 256")
    train = DataLoader(tr_set, batch_sampler=BucketSampler(tr_set.widths, a.batch), collate_fn=collate)
    val = DataLoader(va_set, batch_sampler=BucketSampler(va_set.widths, 128), collate_fn=collate)
    test = DataLoader(te_set, batch_sampler=BucketSampler(te_set.widths, 128), collate_fn=collate)

    model = CRNN()
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(train), pct_start=0.15)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    out = ROOT / "models" / "crnn_handwriting.pt"
    history, best = [], 9.0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for step, (imgs, tg, lens, _) in enumerate(train, 1):
            logp = model(imgs)
            il = torch.full((imgs.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, tg, il, lens)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); tot += loss.item()
            if step % 200 == 0:
                print(f"  ep {ep} step {step}/{len(train)} loss {tot / step:.3f} ({time.time() - t0:.0f}s)", flush=True)
        m = evaluate(model, val)
        history.append({"epoch": ep, "loss": tot / len(train), **m})
        print(f"epoch {ep}: loss {tot / len(train):.3f} val CER {m['cer']:.4f} WER {m['wer']:.4f} "
              f"line-acc {m['line_accuracy']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if m["cer"] < best:
            best = m["cer"]
            torch.save({"model": model.state_dict(), "epoch": ep, "val": m}, out)

    model.load_state_dict(torch.load(out, weights_only=True)["model"])
    res = {"validation_seen_writers": evaluate(model, val), "test_unseen_writers": evaluate(model, test), "history": history}
    (ROOT / "ml" / "results" / "ocr_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
