"""Convert a trained model into the format the website runs in the browser.

model_v2.ipynb saves the model and tokenizer to two folders. This script puts
them together, exports the model to ONNX, and makes an 8-bit quantized copy
(about 4x smaller, nearly as accurate). Transformers.js loads the result:

    out/
      config.json             (includes the label names)
      tokenizer.json, tokenizer_config.json, ...
      onnx/model.onnx
      onnx/model_quantized.onnx   <- what the website downloads

Usage:
    pip install onnx onnxruntime
    python export_onnx.py --model ../exports/model --tokenizer ../exports/tokenizer --out megablunders-onnx

Optionally upload it to the Hugging Face Hub (needs `huggingface-cli login`):
    python export_onnx.py ... --push your-name/megablunders
"""
import argparse
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def export(model_dir, tokenizer, path):
    """Export a text classifier to ONNX with the input and output names Transformers.js expects."""
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).eval()
    enc = tokenizer("An example sentence to trace the model with.", return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in enc]
    dynamic = {n: {0: "batch_size", 1: "sequence_length"} for n in names}
    dynamic["logits"] = {0: "batch_size"}

    class Wrapper(torch.nn.Module):  # positional inputs in a fixed order, logits out
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *inputs):
            return self.m(**dict(zip(names, inputs))).logits

    torch.onnx.export(Wrapper(model), tuple(enc[n] for n in names), str(path), input_names=names,
                      output_names=["logits"], dynamic_axes=dynamic, opset_version=18, dynamo=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="folder with the trained model (config.json + weights)")
    ap.add_argument("--tokenizer", help="tokenizer folder, if separate from --model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--push", help="Hugging Face repo id to upload to, e.g. your-name/megablunders")
    args = ap.parse_args()

    out = Path(args.out)
    onnx_dir = out / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(args.model)
    assert not str(config.id2label[0]).startswith("LABEL_"), "the model has no label names; retrain with model_v2.ipynb"

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    tok.save_pretrained(out)  # tokenizer.json and friends, which Transformers.js reads
    config.save_pretrained(out)
    export(args.model, tok, onnx_dir / "model.onnx")

    quantize_dynamic(onnx_dir / "model.onnx", onnx_dir / "model_quantized.onnx", weight_type=QuantType.QUInt8)
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(f"{f.relative_to(out)}  {f.stat().st_size / 1e6:.1f} MB")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.push)
        print(f"Uploaded to https://huggingface.co/{args.push}")


if __name__ == "__main__":
    main()
