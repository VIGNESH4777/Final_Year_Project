"""
Rebuild PyTorch weights for all-MiniLM-L6-v2 from its ONNX export, so the model
can be fine-tuned where the Hugging Face Hub is not reachable.

Named initialisers map directly; MatMul weights are recovered from the graph
node names (e.g. /encoder/layer.0/attention/self/query/MatMul) and transposed.
The script checks that the PyTorch model reproduces the ONNX outputs.

    python ml/scoring/onnx_to_torch.py
"""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "models" / "minilm"
DST = ROOT / "models" / "minilm_torch"


def main():
    m = onnx.load(str(SRC / "model.onnx"))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    state = {k: torch.tensor(v) for k, v in inits.items() if not k.startswith("onnx::")}
    for node in m.graph.node:
        if node.op_type == "MatMul":
            w = next((i for i in node.input if i in inits and i.startswith("onnx::")), None)
            if w is None:
                continue
            path = node.name.strip("/").rsplit("/", 1)[0].replace("/", ".")  # encoder.layer.0.attention.self.query
            state[f"{path}.weight"] = torch.tensor(inits[w].T.copy())

    cfg = BertConfig.from_json_file(str(SRC / "config.json"))
    model = BertModel(cfg, add_pooling_layer=False).eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if "position_ids" not in k]
    assert not missing and not unexpected, (missing, unexpected)

    tok = Tokenizer.from_file(str(SRC / "tokenizer.json"))
    enc = tok.encode("Backpropagation computes gradients of the loss with respect to the weights.")
    ids = np.array([enc.ids]); mask = np.array([enc.attention_mask])
    ref = ort.InferenceSession(str(SRC / "model.onnx")).run(
        None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
    with torch.no_grad():
        out = model(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask)).last_hidden_state.numpy()
    diff = np.abs(out - ref).max()
    print(f"max |torch - onnx| = {diff:.2e}")
    assert diff < 1e-3
    DST.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(DST)
    for f in ["tokenizer.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"]:
        (DST / f).write_bytes((SRC / f).read_bytes())
    print(f"saved PyTorch MiniLM to {DST}")


if __name__ == "__main__":
    main()
