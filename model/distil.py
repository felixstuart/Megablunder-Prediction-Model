"""Distil the DeBERTa-large ensemble into a small model that runs in the browser.

The ensemble (the teacher, saved by final_ensemble.py) labels every training
sentence, plus a pool of unlabelled ones (--transfer), with its probabilities.
A small student learns to match those probabilities and, where a sentence has
one, its given label. Sentences only the teacher has labelled are where most
of the gain comes from: the teacher has nearly memorised its own training
sentences, so on those its probabilities say little more than the label.

Each student is scored two ways against the same student trained on the
labels alone (no teacher):
- grouped 5-fold cross-validation on the real training sentences, as in
  label_check.py (the teacher saw these sentences, so this flatters the
  distilled student a little)
- once on the held-out real sentences the teacher never saw

Then every student is trained on everything, exported to ONNX with 8-bit
weights (what the website downloads), and scored again in that form.

    python distil.py --teachers models/seed0 models/seed1 models/seed2 --train real.csv \
        --holdout holdout.csv --extra llm.csv tgt*.csv --transfer transfer.csv --out students
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

LABELS = ["AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"]
STUDENTS = {  # name: (Hugging Face id, learning rate)
    "electra_small": ("google/electra-small-discriminator", 1e-4),
    "deberta_xsmall": ("microsoft/deberta-v3-xsmall", 5e-5),
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T, ALPHA = 2.0, 0.7  # softening temperature; weight on matching the teacher vs. the given label


def load(path):
    d = pd.read_csv(path)
    cols = ["text", "label"] + (["group"] if "group" in d.columns else [])
    d = d[cols].dropna(subset=["text", "label"])
    d["text"] = d["text"].astype(str).str.strip()
    d["label"] = d["label"].astype(str).str.strip().str.upper()
    return d[d["label"].isin(LABELS)].drop_duplicates("text").reset_index(drop=True)


@torch.no_grad()
def teacher_probs(dirs, texts):
    total = np.zeros((len(texts), len(LABELS)))
    for d in dirs:
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(DEVICE).eval()
        if DEVICE == "cuda":
            model.half()
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=192, return_tensors="pt").to(DEVICE)
            total[i:i + 64] += torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
        del model
        torch.cuda.empty_cache()
        print("labelled with", d, flush=True)
    return total / len(dirs)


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
        labels = inputs.pop("labels")
        out = model(**inputs)
        known = labels >= 0  # sentences only the teacher has labelled have label -1
        ce = F.cross_entropy(out.logits[known], labels[known]) if known.any() else out.logits.sum() * 0
        if teach is None:
            loss = ce
        else:
            # the teacher's probabilities, softened by the same temperature as the student's
            target = F.softmax(torch.log(teach.to(out.logits).clamp_min(1e-6)) / T, -1)
            kl = F.kl_div(F.log_softmax(out.logits / T, -1), target, reduction="batchmean") * T * T
            loss = ALPHA * kl + (1 - ALPHA) * ce
        return (loss, out) if return_outputs else loss


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teachers", nargs="+", required=True, help="folders of the ensemble members")
    ap.add_argument("--train", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--transfer", help="CSV of unlabelled sentences (text) for the teacher to label")
    ap.add_argument("--students", nargs="*", default=list(STUDENTS))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--real-upsample", type=int, default=3)
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    real, hold = load(args.train), load(args.holdout)
    known = set(real["text"]) | set(hold["text"])
    extra = pd.concat([load(p) for p in args.extra], ignore_index=True) if args.extra else real.iloc[:0]
    extra = extra[~extra["text"].isin(known)].drop_duplicates("text")
    transfer = pd.read_csv(args.transfer)[["text"]].dropna() if args.transfer else pd.DataFrame({"text": []})
    transfer["text"] = transfer["text"].astype(str).str.strip()
    transfer = transfer[~transfer["text"].isin(known | set(extra["text"]))].drop_duplicates("text")
    transfer["label"] = None

    everything = pd.concat([real[["text", "label"]], extra[["text", "label"]], transfer], ignore_index=True)
    probs = teacher_probs(args.teachers, list(everything["text"]))
    teach = dict(zip(everything["text"], probs))
    labelled = everything[everything["label"].notna()]
    agree = (probs[:len(labelled)].argmax(1) == labelled["label"].map(LABELS.index).values).mean()
    tdist = pd.Series([LABELS[i] for i in probs[len(labelled):].argmax(1)]).value_counts().to_dict()
    print(f"{len(real)} real, {len(extra)} extra, {len(transfer)} unlabelled; teacher agrees with the given "
          f"labels on {agree:.1%}; it labels the unlabelled ones {tdist}", flush=True)
    os.makedirs(args.out, exist_ok=True)

    def pool(real_rows, distil):
        rows = [real_rows] * args.real_upsample + [extra]
        if distil:
            rows.append(transfer)
        return pd.concat(rows, ignore_index=True)[["text", "label"]]

    def train(name, rows, distil, seed):
        model_id, lr = STUDENTS[name]
        tok = AutoTokenizer.from_pretrained(model_id)
        d = {"text": list(rows["text"]), "labels": [LABELS.index(l) if isinstance(l, str) else -1 for l in rows["label"]]}
        if distil:
            d["teacher"] = [list(map(float, teach[t])) for t in rows["text"]]
        ds = Dataset.from_dict(d).map(lambda b: tok(b["text"], truncation=True, max_length=192), batched=True,
                                      remove_columns=["text"])
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
            label2id={l: i for i, l in enumerate(LABELS)}).float()
        targs = TrainingArguments(output_dir="student-tmp", max_steps=args.steps, learning_rate=lr,
                                  per_device_train_batch_size=32, weight_decay=0.01,
                                  warmup_steps=int(0.1 * args.steps), fp16=DEVICE == "cuda", save_strategy="no",
                                  report_to="none", logging_strategy="no", seed=seed,
                                  remove_unused_columns=False)
        tr = DistilTrainer(model=model, args=targs, train_dataset=ds, data_collator=Collator(tok))
        tr.train()
        return tr, tok

    @torch.no_grad()
    def predict(model, tok, texts):
        model.eval()
        out = []
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=192, return_tensors="pt").to(model.device)
            out.append(model(**enc).logits.float().argmax(-1).cpu().numpy())
        return np.concatenate(out)

    def score(gold, pred):
        y = np.array([LABELS.index(l) for l in gold])
        return round(float((pred == y).mean()), 3), round(float(f1_score(y, pred, average="macro")), 3)

    results = {}

    def save():
        json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)

    for name in args.students:
        for distil in (False, True):
            key = f"{name}_{'distilled' if distil else 'labels_only'}"
            r = results[key] = {}
            if not args.no_cv:
                pred = np.zeros(len(real), dtype=int)
                y = real["label"].map(LABELS.index).values
                folds = StratifiedGroupKFold(5, shuffle=True, random_state=0).split(real, y, real["group"])
                for f, (tr_i, te_i) in enumerate(folds):
                    print(f"{key}: part {f + 1}/5", flush=True)
                    tr, tok = train(name, pool(real.iloc[tr_i], distil), distil, f)
                    pred[te_i] = predict(tr.model, tok, list(real["text"].iloc[te_i]))
                    del tr
                    torch.cuda.empty_cache()
                r["cv_acc"], r["cv_f1"] = score(real["label"], pred)
                print(key, "cross-validation", r["cv_acc"], r["cv_f1"], flush=True)
            tr, tok = train(name, pool(real, distil), distil, 0)
            r["holdout_acc"], r["holdout_f1"] = score(hold["label"], predict(tr.model, tok, list(hold["text"])))
            print(key, "held out (PyTorch)", r["holdout_acc"], r["holdout_f1"], flush=True)
            folder = os.path.join(args.out, key)
            tr.model.save_pretrained(folder)
            tok.save_pretrained(folder)
            del tr
            torch.cuda.empty_cache()
            onnx = folder + "_onnx"
            here = os.path.dirname(os.path.abspath(__file__))
            if sh(f"{sys.executable} {here}/export_onnx.py --model {folder} --out {onnx}"):
                import onnxruntime as ort
                q8 = f"{onnx}/onnx/model_quantized.onnx"
                os.remove(f"{onnx}/onnx/model.onnx")
                sess = ort.InferenceSession(q8, providers=["CPUExecutionProvider"])
                otok = AutoTokenizer.from_pretrained(onnx)
                names = {i.name for i in sess.get_inputs()}
                preds = []
                for t in hold["text"]:
                    enc = otok(t, return_tensors="np", truncation=True, max_length=192)
                    preds.append(sess.run(None, {k: v for k, v in enc.items() if k in names})[0].argmax(-1)[0])
                r["onnx_q8_holdout_acc"], r["onnx_q8_holdout_f1"] = score(hold["label"], np.array(preds))
                r["onnx_q8_mb"] = round(os.path.getsize(q8) / 1e6, 1)
                print(key, "held out (8-bit ONNX)", r["onnx_q8_holdout_acc"], f"{r['onnx_q8_mb']} MB", flush=True)
            save()

    print("\nSUMMARY")
    for k, r in results.items():
        print(k, r)


if __name__ == "__main__":
    main()
