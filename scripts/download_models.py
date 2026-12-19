"""
Download the pre-trained MiniLM (Sentence-BERT) encoder used by the scorer.

The ONNX export of sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0) is fetched
from a pinned GitHub commit and every file is checked against its SHA-256.
The trained project models (CRNN, scorer) are already in models/.

    python scripts/download_models.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "models" / "minilm"
BASE = ("https://raw.githubusercontent.com/sspcodeflix/textembedding-model-weights/"
        "70df87c74905102ee14f2ee3ae33ccb5cb6a4825/all-MiniLM-L6-v2-onnx/")
FILES = {
    "config.json": "1b4d8e2a3988377ed8b519a31d8d31025a25f1c5f8606998e8014111438efcd7",
    "model.onnx": "bbd7b466f6d58e646fdc2bd5fd67b2f5e93c0b687011bd4548c420f7bd46f0c5",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "tokenizer_config.json": "abda01c8c14c5151ae498aceb30db406d6b91242c394fd88d3b6fd5a63a101e6",
    "tokenizer.json": "59f410da6d9dad2025f0e53b6c45554a3b3a0a5c574927f201e99d0217c1a26b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = DEST / name
        if path.exists() and sha256(path) == digest:
            print(f"ok        {name}")
            continue
        print(f"download  {name} ...", flush=True)
        urllib.request.urlretrieve(BASE + name, path)
        if sha256(path) != digest:
            path.unlink()
            sys.exit(f"checksum mismatch for {name}; download aborted")
    print(f"MiniLM encoder ready in {DEST}")


if __name__ == "__main__":
    main()
