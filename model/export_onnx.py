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
    pip install "optimum[onnxruntime]"
    python export_onnx.py --model ../exports/model --tokenizer ../exports/tokenizer --out megablunders-onnx

Optionally upload it to the Hugging Face Hub (needs `huggingface-cli login`):
    python export_onnx.py ... --push your-name/megablunders
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from optimum.exporters.onnx import main_export
from transformers import AutoConfig, AutoTokenizer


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

    with tempfile.TemporaryDirectory() as tmp:
        # one folder with both model and tokenizer, as the exporter expects
        shutil.copytree(args.model, tmp, dirs_exist_ok=True)
        AutoTokenizer.from_pretrained(args.tokenizer or args.model).save_pretrained(tmp)
        main_export(tmp, output=tmp + "/onnx", task="text-classification", opset=18)
        shutil.copy(tmp + "/onnx/model.onnx", onnx_dir / "model.onnx")
        for f in Path(tmp, "onnx").iterdir():
            if f.suffix == ".json" or f.name.endswith(".model") or f.name == "vocab.txt":
                shutil.copy(f, out / f.name)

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
