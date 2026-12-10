"""Train the final classifier as an ensemble and score it once on held-out real sentences.

Each member is trained on all the real training sentences (repeated
--real-upsample times) plus the extra data, with its own seed. The members'
probabilities are averaged. The held-out sentences are never trained on, and
none of the choices made in this project's label checks used them, so the
score printed here is the honest one to report.

    python final_ensemble.py --train real.csv --holdout holdout.csv --extra llm.csv tgt*.csv \
        --model microsoft/deberta-v3-large --lr 1e-5 --seeds 3 --save models

With --save, each member is written (16-bit) to models/seed<n>, and the
ensemble's probabilities on every training sentence to models/soft_labels.csv,
for distilling into a small model for the browser.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

LABELS = ["AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"]


def load(path):
    d = pd.read_csv(path)
    d = d[["text", "label"]].dropna()
    d["text"] = d["text"].astype(str).str.strip()
    d["label"] = d["label"].astype(str).str.strip().str.upper()
    return d[d["label"].isin(LABELS)].drop_duplicates("text").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="real training sentences (text, label)")
    ap.add_argument("--holdout", required=True, help="real sentences kept back for the final score")
    ap.add_argument("--extra", nargs="*", default=[], help="CSVs of extra training data")
    ap.add_argument("--real-upsample", type=int, default=3)
    ap.add_argument("--model", default="microsoft/deberta-v3-large")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3, help="ensemble members")
    ap.add_argument("--save", help="folder for the members and the soft labels")
    args = ap.parse_args()

    real, hold = load(args.train), load(args.holdout)
    extra = pd.concat([load(p) for p in args.extra], ignore_index=True) if args.extra else real.iloc[:0]
    extra = extra[~extra["text"].isin(set(real["text"]) | set(hold["text"]))]
    pool = pd.concat([real] * args.real_upsample + [extra], ignore_index=True)
    print(f"Training on {len(real)} real sentences (x{args.real_upsample}) and {len(extra)} extra; "
          f"{len(hold)} held out", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    collator = DataCollatorWithPadding(tok)

    def dataset(d):
        return Dataset.from_dict({"text": list(d["text"]), "label": [LABELS.index(l) for l in d["label"]]}).map(
            lambda b: tok(b["text"], truncation=True, max_length=192), batched=True)

    train, hold_ds = dataset(pool), dataset(hold)
    unique = pd.concat([real, extra], ignore_index=True)
    unique_ds = dataset(unique) if args.save else None
    y = np.array([LABELS.index(l) for l in hold["label"]])

    def score(p):
        pred = p.argmax(1)
        return (pred == y).mean(), f1_score(y, pred, average="macro", labels=range(len(LABELS)))

    hold_probs, soft = [], np.zeros((len(unique), len(LABELS)))
    for seed in range(args.seeds):
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS)).float()
        model.config.id2label = dict(enumerate(LABELS))
        model.config.label2id = {l: i for i, l in enumerate(LABELS)}
        targs = TrainingArguments(output_dir="final-tmp", max_steps=args.steps, learning_rate=args.lr,
                                  per_device_train_batch_size=8, weight_decay=0.01,
                                  warmup_steps=int(0.1 * args.steps), fp16=torch.cuda.is_available(),
                                  save_strategy="no", report_to="none", logging_strategy="no", seed=seed)
        trainer = Trainer(model=model, args=targs, train_dataset=train, data_collator=collator)
        trainer.train()
        p = torch.softmax(torch.tensor(trainer.predict(hold_ds).predictions), -1).numpy()
        hold_probs.append(p)
        acc, f1 = score(p)
        print(f"member {seed + 1}: held-out accuracy {acc:.1%}, macro F1 {f1:.3f}", flush=True)
        if args.save:
            soft += torch.softmax(torch.tensor(trainer.predict(unique_ds).predictions), -1).numpy()
            out = os.path.join(args.save, f"seed{seed}")
            model.half().save_pretrained(out)
            tok.save_pretrained(out)
        del trainer, model
        torch.cuda.empty_cache()

    probs = np.mean(hold_probs, 0)
    acc, f1 = score(probs)
    print(f"\nEnsemble of {args.seeds}: held-out accuracy {acc:.1%}, macro F1 {f1:.3f} "
          f"({int(round(acc * len(y)))} of {len(y)})")
    hold["model_says"] = [LABELS[i] for i in probs.argmax(1)]
    hold["model_prob"] = probs.max(1).round(2)
    wrong = hold[hold["label"] != hold["model_says"]]
    for _, r in wrong.iterrows():
        print(f"  {r['label']} -> {r['model_says']} ({r['model_prob']:.2f}): {r['text']}")

    if args.save:
        soft /= args.seeds
        out = unique.copy()
        for i, l in enumerate(LABELS):
            out[l] = soft[:, i].round(4)
        out.to_csv(os.path.join(args.save, "soft_labels.csv"), index=False)
        hold.to_csv(os.path.join(args.save, "holdout_predictions.csv"), index=False)


if __name__ == "__main__":
    main()
