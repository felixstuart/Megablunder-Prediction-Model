"""List the real sentences whose label the model doubts, for checking by hand.

Every sentence is predicted by a model that never saw it: the data is split
into 5 parts, a model is trained on 4 and predicts the 5th, and this repeats
until every part has been predicted. That runs for a few different splits and
the predictions are averaged. A sentence is listed when the models give its
label a low probability and agree on something else. That can mean a wrong
label, or a sentence that is just hard: you decide which.

    python label_check.py --input ../megablunders.csv --out label_check.csv

The CSV is sorted with the strongest doubts first. Takes about 20 minutes on a
laptop CPU with the default model (ELECTRA-small).
"""
import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

LABELS = ["AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="label_check.csv")
    ap.add_argument("--model", default="google/electra-small-discriminator")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3, help="different 5-way splits to average over")
    ap.add_argument("--max-prob", type=float, default=0.3,
                    help="list sentences whose label gets at most this probability")
    args = ap.parse_args()

    real = pd.read_csv(args.input)[["text", "label"]].dropna()
    real["text"] = real["text"].astype(str).str.strip()
    real["label"] = real["label"].astype(str).str.strip().str.upper()
    real = real.drop_duplicates("text").reset_index(drop=True)
    y = real["label"].map(LABELS.index).to_numpy()

    tok = AutoTokenizer.from_pretrained(args.model)
    collator = DataCollatorWithPadding(tok)

    def dataset(idx):
        return Dataset.from_dict({"text": list(real["text"].iloc[idx]), "label": list(y[idx])}).map(
            lambda b: tok(b["text"], truncation=True, max_length=192), batched=True)

    probs = np.zeros((len(real), len(LABELS)))
    for rep in range(args.repeats):
        folds = StratifiedKFold(5, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(folds.split(real, y)):
            print(f"split {rep + 1}/{args.repeats}, part {fold + 1}/5", flush=True)
            set_seed(rep * 10 + fold)
            model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS))
            targs = TrainingArguments(output_dir="label-check-tmp", num_train_epochs=args.epochs,
                                      learning_rate=args.lr, per_device_train_batch_size=8, weight_decay=0.01,
                                      warmup_steps=int(0.1 * args.epochs * -(-len(tr) // 8)),
                                      save_strategy="no", report_to="none", logging_strategy="no",
                                      seed=rep * 10 + fold)
            trainer = Trainer(model=model, args=targs, train_dataset=dataset(tr), data_collator=collator)
            trainer.train()
            logits = trainer.predict(dataset(te)).predictions
            probs[te] += torch.softmax(torch.tensor(logits), -1).numpy()
    probs /= args.repeats

    pred = probs.argmax(1)
    real["label_prob"] = probs[np.arange(len(real)), y].round(2)
    real["model_says"] = [LABELS[i] for i in pred]
    real["model_prob"] = probs.max(1).round(2)
    real["check"] = ""
    print(f"\nAccuracy of the held-out predictions: {(pred == y).mean():.1%}")

    doubtful = real[(real["label_prob"] <= args.max_prob) & (pred != y)]
    doubtful = doubtful.sort_values("label_prob")[["label", "model_says", "label_prob", "model_prob", "text", "check"]]
    doubtful.to_csv(args.out, index=False)
    print(f"{len(doubtful)} of {len(real)} sentences to check, written to {args.out}")
    print("Write the correct label (or 'ok') in the check column.")


if __name__ == "__main__":
    main()
