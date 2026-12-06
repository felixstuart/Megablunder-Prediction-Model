"""Train DeBERTa-v3-base and -large on Kaggle's GPU, then test how small they can get.

A Kaggle script (GPU and internet on, with the Megablunder dataset as an
input). It:

1. clones this repo and builds the extra training data (Simple Wikipedia
   synthetic sentences + converted Problem Creator questions),
2. trains model_v2.ipynb with each model on real + extra data,
3. exports each to ONNX and makes two compressed copies for the browser:
   8-bit (model_quantized.onnx) and 4-bit weights with 8-bit embeddings
   (model_q4.onnx), and
4. scores every version on the same real test sentences and hard sentences, and
5. distils the best DeBERTa (the teacher) into ELECTRA-small (the student,
   ~14 MB in the browser): the student learns the teacher's full probability
   spread over the 9 labels, on 3x more generated sentences than the teacher
   saw. An ELECTRA-small trained on the same data without the teacher is the
   comparison.

Results go to /kaggle/working/results.json; the browser-ready models to
/kaggle/working/onnx_<model>/.
"""
import gc
import glob
import json
import os
import shutil
import subprocess
import time

BRANCH = "claude/sleepy-mayer-y3y807"
MODELS = {
    # name: (Hugging Face id, learning rate, batch size)
    "deberta_base": ("microsoft/deberta-v3-base", 2e-5, 16),
    # 16 per GPU ran out of memory on Kaggle's T4s
    "deberta_large": ("microsoft/deberta-v3-large", 1e-5, 4),
}
W = "/kaggle/working"


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"rm -rf repo && git clone -q --depth 1 -b {BRANCH} https://github.com/felixstuart/Megablunder-Prediction-Model.git repo")
sh("rm -rf problem_creator && git clone -q --depth 1 https://github.com/isaacwu2000/Megablunder-Problem-Creator problem_creator")
# Kaggle's preinstalled diffusers doesn't match its huggingface_hub and breaks optimum's ONNX exporter
sh("pip uninstall -q -y diffusers")
sh("pip install -q spacy lemminflect 'optimum[onnxruntime]' onnx onnx_ir")
sh("python -m spacy download en_core_web_sm -q")

import pandas as pd  # noqa: E402

REAL = next(p for p in glob.glob("/kaggle/input/**/*.csv", recursive=True)
            if {"text", "label"} <= set(pd.read_csv(p, nrows=2).columns))
print("Real data:", REAL)

sh(f"python repo/data_gen/generate.py --hf wikimedia/wikipedia --hf-config 20231101.simple "
   f"--per-class 3000 --max-minutes 45 --out {W}/synthetic_big.csv")
# the teachers train on 1000 per class; the student also gets the rest, labelled by the teacher
_big = pd.read_csv(f"{W}/synthetic_big.csv")
_big.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 1000), random_state=42)) \
    .to_csv(f"{W}/synthetic.csv", index=False)
sh(f"python repo/data_gen/problem_creator.py --input problem_creator/problems/all_problems.csv "
   f"--out {W}/problem_creator.csv --exclude {REAL}")

import logging  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
import onnx  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

nb = json.load(open("repo/model/model_v2.ipynb"))
CELLS = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def scores(gold, pred, labels):
    return {"acc": accuracy_score(gold, pred),
            "f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0)}


def onnx_predict(path, tok, texts, id2label):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    preds = []
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], padding=True, truncation=True, max_length=192, return_tensors="np")
        logits = sess.run(None, {k: v for k, v in enc.items() if k in names})[0]
        preds += [id2label[int(j)] for j in logits.argmax(1)]
    return preds


def mb(path):
    return round(os.path.getsize(path) / 1e6, 1)


results = []
for name, (model_id, lr, batch) in MODELS.items():
    t0 = time.time()
    out = f"{W}/exports_{name}"
    ns = {"__name__": "__main__"}
    exec(CELLS[0], ns)
    ns.update(REAL_DATA=REAL, MODEL_NAME=model_id, LEARNING_RATE=lr, BATCH_SIZE=batch, EPOCHS=5, PATIENCE=2,
              SYNTHETIC_DATA=[f"{W}/synthetic.csv", f"{W}/problem_creator.csv"])
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}", flush=True)
    try:
        for src in CELLS[1:]:
            exec(src.replace('"../exports/model"', repr(out + "/model"))
                    .replace('"../exports/tokenizer"', repr(out + "/tokenizer")), ns)
    except Exception as e:  # e.g. out of GPU memory: skip this model, keep the others and the distillation
        print(f"Training {name} failed:", e, flush=True)
        for d in glob.glob("megablunders-v2*"):
            shutil.rmtree(d, ignore_errors=True)
        del ns
        gc.collect()
        torch.cuda.empty_cache()
        continue

    labels = ns["LABELS"]
    split = {k: ns[k] for k in ("real_train", "real_val", "real_test", "hard_texts", "hard_gold", "LABELS",
                                "label2id", "id2label", "build_training_set", "train_df")}
    val_f1 = f1_score(ns["real_val"]["label"], ns["predict"](list(ns["real_val"]["text"])), labels=labels,
                      average="macro", zero_division=0)
    test_texts, test_gold = list(ns["real_test"]["text"]), list(ns["real_test"]["label"])
    hard_texts, hard_gold = list(ns["hard_texts"]), list(ns["hard_gold"])
    row = {"run": name, "train_minutes": round((time.time() - t0) / 60, 1),
           "val_f1": val_f1,
           "pytorch": {"test": scores(test_gold, ns["test_preds"], labels),
                       "hard": scores(hard_gold, ns["hard_preds"], labels)}}

    # free the GPU before exporting
    for d in glob.glob("megablunders-v2*"):
        shutil.rmtree(d, ignore_errors=True)
    del ns
    gc.collect()
    torch.cuda.empty_cache()

    # ONNX export + 8-bit (same as the website uses for ELECTRA)
    try:
        onnx_out = f"{W}/onnx_{name}"
        sh(f"python repo/model/export_onnx.py --model {out}/model --tokenizer {out}/tokenizer --out {onnx_out}")
        fp32 = f"{onnx_out}/onnx/model.onnx"
        q8 = f"{onnx_out}/onnx/model_quantized.onnx"

        # 4-bit matrix weights, then 8-bit for the embedding table (the biggest single tensor in DeBERTa-v3)
        q4 = f"{onnx_out}/onnx/model_q4.onnx"
        tmp4 = f"{onnx_out}/onnx/tmp_q4.onnx"
        try:
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
            logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
            quant = MatMulNBitsQuantizer(onnx.load(fp32), block_size=32, is_symmetric=True)
            quant.process()
            quant.model.save_model_to_file(tmp4, use_external_data_format=False)
            quantize_dynamic(tmp4, q4, op_types_to_quantize=["Gather"], weight_type=QuantType.QUInt8)
            os.remove(tmp4)
        except Exception as e:  # keep going with the 8-bit model if 4-bit isn't supported
            print("4-bit quantization failed:", e)

        tok = AutoTokenizer.from_pretrained(onnx_out)
        id2label = {int(k): v for k, v in json.load(open(f"{onnx_out}/config.json"))["id2label"].items()}
        for tag, path in [("onnx_fp32", fp32), ("onnx_q8", q8), ("onnx_q4", q4)]:
            if os.path.exists(path):
                row[tag] = {"mb": mb(path),
                            "test": scores(test_gold, onnx_predict(path, tok, test_texts, id2label), labels),
                            "hard": scores(hard_gold, onnx_predict(path, tok, hard_texts, id2label), labels)}
        os.remove(fp32)  # too big to keep around; the compressed copies are what a browser would use
    except Exception as e:  # keep the PyTorch scores and move on to the next model
        print(f"ONNX export of {name} failed:", e, flush=True)
    row["_out"], row["_split"] = out, split

    results.append(row)
    save = lambda: json.dump([{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
                             open(f"{W}/results.json", "w"), indent=1)
    save()
    print(json.dumps({k: v for k, v in results[-1].items() if not k.startswith("_")}, indent=1), flush=True)

# ---------------------------------------------------------------- distillation
import torch.nn.functional as F  # noqa: E402
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,  # noqa: E402
                          EarlyStoppingCallback, Trainer, TrainingArguments)
from datasets import Dataset  # noqa: E402

teacher_row = max(results, key=lambda r: r["val_f1"])
print(f"\nTeacher: {teacher_row['run']} (validation macro F1 {teacher_row['val_f1']:.3f})", flush=True)
S = teacher_row["_split"]
LABELS, label2id, id2label = S["LABELS"], S["label2id"], S["id2label"]
for r in results:
    if r is not teacher_row:
        shutil.rmtree(r["_out"], ignore_errors=True)

ttok = AutoTokenizer.from_pretrained(teacher_row["_out"] + "/tokenizer")
teacher = AutoModelForSequenceClassification.from_pretrained(teacher_row["_out"] + "/model").cuda().half().eval()


@torch.no_grad()
def teacher_logits(texts):
    out = []
    for i in range(0, len(texts), 64):
        enc = ttok(texts[i:i + 64], padding=True, truncation=True, max_length=192, return_tensors="pt").to("cuda")
        out.append(teacher(**enc).logits.float().cpu())
    return torch.cat(out).numpy()


# student's training pool: real (x3) + all generated sentences + Problem Creator, minus anything in the test data
held_out = set(S["real_val"]["text"]) | set(S["real_test"]["text"]) | set(S["hard_texts"])
pool = pd.concat([S["real_train"]] * 3 + [pd.read_csv(f"{W}/synthetic_big.csv"), pd.read_csv(f"{W}/problem_creator.csv")],
                 ignore_index=True)[["text", "label"]]
pool = pool[~pool["text"].isin(held_out)].sample(frac=1, random_state=42).reset_index(drop=True)
pool_logits = teacher_logits(list(pool["text"]))
agree = (pool_logits.argmax(1) == pool["label"].map(label2id).values).mean()
print(f"Student pool: {len(pool)} sentences; teacher agrees with the given label on {agree:.1%}", flush=True)
del teacher
gc.collect()
torch.cuda.empty_cache()

STUDENT = "google/electra-small-discriminator"
stok = AutoTokenizer.from_pretrained(STUDENT)
T, ALPHA = 2.0, 0.7   # softening temperature; weight on matching the teacher vs. the given label


def encode(df, logits=None):
    d = {"text": list(df["text"]), "labels": [label2id[x] for x in df["label"]]}
    if logits is not None:
        d["teacher"] = [list(map(float, x)) for x in logits]
    ds = Dataset.from_dict(d)
    return ds.map(lambda b: stok(b["text"], truncation=True, max_length=192), batched=True, remove_columns=["text"])


class Collator(DataCollatorWithPadding):
    def __call__(self, features):
        teach = [f.pop("teacher") for f in features] if "teacher" in features[0] else None
        batch = super().__call__(features)
        if teach is not None:
            batch["teacher"] = torch.tensor(teach)
        return batch


class DistilTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        teach = inputs.pop("teacher", None)
        out = model(**inputs)
        loss = out.loss
        if teach is not None:
            kl = F.kl_div(F.log_softmax(out.logits / T, -1), F.softmax(teach.to(out.logits) / T, -1),
                          reduction="batchmean") * T * T
            loss = ALPHA * kl + (1 - ALPHA) * out.loss
        return (loss, out) if return_outputs else loss


def metrics(p):
    pred = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, pred),
            "macro_f1": f1_score(p.label_ids, pred, average="macro", zero_division=0)}


def train_student(name, distil):
    torch.manual_seed(42)
    model = AutoModelForSequenceClassification.from_pretrained(STUDENT, num_labels=len(LABELS),
                                                               id2label=id2label, label2id=label2id)
    steps = int(np.ceil(len(pool) / 32))
    args = TrainingArguments(output_dir=f"student-{name}", eval_strategy="epoch", save_strategy="epoch",
                             learning_rate=1e-4, per_device_train_batch_size=32, per_device_eval_batch_size=64,
                             num_train_epochs=10, warmup_steps=steps, weight_decay=0.01, fp16=True,
                             load_best_model_at_end=True, metric_for_best_model="macro_f1", save_total_limit=1,
                             remove_unused_columns=False, report_to=[], seed=42)
    tr = DistilTrainer(model=model, args=args, train_dataset=encode(pool, pool_logits if distil else None),
                       eval_dataset=encode(S["real_val"]), data_collator=Collator(stok), compute_metrics=metrics,
                       callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
    tr.train()
    out = f"{W}/student_{name}"
    tr.save_model(out)
    stok.save_pretrained(out)
    shutil.rmtree(f"student-{name}", ignore_errors=True)
    onnx_out = f"{W}/onnx_student_{name}"
    sh(f"python repo/model/export_onnx.py --model {out} --out {onnx_out}")
    os.remove(f"{onnx_out}/onnx/model.onnx")
    q8 = f"{onnx_out}/onnx/model_quantized.onnx"
    tok = AutoTokenizer.from_pretrained(onnx_out)
    id2label = {int(k): v for k, v in json.load(open(f"{onnx_out}/config.json"))["id2label"].items()}
    test_texts, test_gold = list(S["real_test"]["text"]), list(S["real_test"]["label"])
    hard_texts, hard_gold = list(S["hard_texts"]), list(S["hard_gold"])
    row = {"run": f"electra_small_{name}", "onnx_q8": {
        "mb": mb(q8),
        "test": scores(test_gold, onnx_predict(q8, tok, test_texts, id2label), LABELS),
        "hard": scores(hard_gold, onnx_predict(q8, tok, hard_texts, id2label), LABELS)}}
    print(json.dumps(row, indent=1), flush=True)
    results.append(row)
    save()


train_student("no_teacher", distil=False)
train_student("distilled", distil=True)

print("\nSUMMARY")
for r in results:
    print(r["run"], {k: (round(v["test"]["acc"], 3), round(v["hard"]["acc"], 3), v.get("mb"))
                     for k, v in r.items() if isinstance(v, dict) and "test" in v})
