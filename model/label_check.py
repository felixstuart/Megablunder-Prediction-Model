"""List the real sentences whose label the model doubts, for checking by hand.

Every sentence is predicted by a model that never saw it: the data is split
into 5 parts, a model is trained on 4 and predicts the 5th, and this repeats
until every part has been predicted. That runs for a few different splits and
the predictions are averaged. A sentence is listed when the models give its
label a low probability and agree on something else. That can mean a wrong
label, or a sentence that is just hard: you decide which.

    python label_check.py --input ../megablunders.csv --out label_check.csv

The CSV is sorted with the strongest doubts first. Takes about 20 minutes on a
laptop CPU with the default model (ELECTRA-small). On a GPU it trains in
16-bit; to compare step counts with a CPU run, use one GPU
(CUDA_VISIBLE_DEVICES=0), since the batch is 8 per device.

The held-out accuracy it prints is also a steadier measure than the notebook's
cross-validation, because every model trains on all of its 4 parts (the
notebook keeps some back for early stopping) and it averages several splits.
So it doubles as a way to test extra training data; leave out --out to skip
the list:

    python label_check.py --input ../megablunders.csv --extra llm.csv --steps 350
    python label_check.py --input ../megablunders.csv --train-fraction 0.5 --steps 350

If the input has a `group` column, sentences that share a group (such as a
sentence and a reworded copy of it) are always in the same part, so the model
is never tested on a near-copy of something it trained on.

Extra data is only ever trained on, never scored. Rows with an `original`
column (from data_gen/augment.py) are used only when their original sentence
is in the training parts.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

LABELS = ["AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", help="CSV for the list of doubtful labels")
    ap.add_argument("--extra", nargs="*", default=[], help="CSVs of extra training data (text, label)")
    ap.add_argument("--real-upsample", type=int, default=3,
                    help="with --extra, repeat the real training sentences this many times")
    ap.add_argument("--train-fraction", type=float, default=1.0,
                    help="train on this share of the real training sentences (for a learning curve)")
    ap.add_argument("--steps", type=int, default=0,
                    help="training steps per model instead of --epochs, to compare runs with more or less data")
    ap.add_argument("--model", default="google/electra-small-discriminator")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3, help="different 5-way splits to average over")
    ap.add_argument("--max-prob", type=float, default=0.3,
                    help="list sentences whose label gets at most this probability")
    args = ap.parse_args()

    real = pd.read_csv(args.input)
    real = real[["text", "label"] + (["group"] if "group" in real.columns else [])].dropna(subset=["text", "label"])
    real["text"] = real["text"].astype(str).str.strip()
    real["label"] = real["label"].astype(str).str.strip().str.upper()
    real = real.drop_duplicates("text").reset_index(drop=True)
    y = real["label"].map(LABELS.index).to_numpy()

    tok = AutoTokenizer.from_pretrained(args.model)
    collator = DataCollatorWithPadding(tok)

    extra = pd.concat([pd.read_csv(p) for p in args.extra], ignore_index=True) if args.extra else None
    if extra is not None:
        extra = extra[extra["label"].isin(LABELS) & ~extra["text"].isin(set(real["text"]))]

    def dataset(texts, labels):
        return Dataset.from_dict({"text": list(texts), "label": [int(l) for l in labels]}).map(
            lambda b: tok(b["text"], truncation=True, max_length=192), batched=True)

    def training_set(tr, seed):
        if args.train_fraction < 1:
            tr, _ = train_test_split(tr, train_size=args.train_fraction, stratify=y[tr], random_state=seed)
        texts, labels = list(real["text"].iloc[tr]), list(y[tr])
        if extra is not None:
            texts, labels = texts * args.real_upsample, labels * args.real_upsample
            ex = extra
            if "original" in ex.columns:
                ex = ex[ex["original"].isna() | ex["original"].isin(set(real["text"].iloc[tr]))]
            texts += list(ex["text"])
            labels += [LABELS.index(l) for l in ex["label"]]
        return dataset(texts, labels)

    probs = np.zeros((len(real), len(LABELS)))
    for rep in range(args.repeats):
        if "group" in real.columns:  # sentences in one group (e.g. a sentence and its rewrite) stay together
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(real, y, real["group"])
        else:
            folds = StratifiedKFold(5, shuffle=True, random_state=rep).split(real, y)
        for fold, (tr, te) in enumerate(folds):
            print(f"split {rep + 1}/{args.repeats}, part {fold + 1}/5", flush=True)
            set_seed(rep * 10 + fold)
            model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS)).float()
            train = training_set(tr, rep * 10 + fold)
            steps = args.steps or args.epochs * -(-len(train) // 8)
            targs = TrainingArguments(output_dir="label-check-tmp", max_steps=steps,
                                      learning_rate=args.lr, per_device_train_batch_size=8, weight_decay=0.01,
                                      warmup_steps=int(0.1 * steps), fp16=torch.cuda.is_available(),
                                      save_strategy="no", report_to="none", logging_strategy="no",
                                      seed=rep * 10 + fold)
            trainer = Trainer(model=model, args=targs, train_dataset=train, data_collator=collator)
            trainer.train()
            logits = trainer.predict(dataset(real["text"].iloc[te], y[te])).predictions
            probs[te] += torch.softmax(torch.tensor(logits), -1).numpy()
    probs /= args.repeats

    pred = probs.argmax(1)
    real["label_prob"] = probs[np.arange(len(real)), y].round(2)
    real["model_says"] = [LABELS[i] for i in pred]
    real["model_prob"] = probs.max(1).round(2)
    real["check"] = ""
    print(f"\nAccuracy of the held-out predictions: {(pred == y).mean():.1%}, "
          f"macro F1 {f1_score(y, pred, average='macro'):.3f}")
    if not args.out:
        return

    doubtful = real[(real["label_prob"] <= args.max_prob) & (pred != y)]
    doubtful = doubtful.sort_values("label_prob")[["label", "model_says", "label_prob", "model_prob", "text", "check"]]
    doubtful.to_csv(args.out, index=False)
    print(f"{len(doubtful)} of {len(real)} sentences to check, written to {args.out}")
    print("Write the correct label (or 'ok') in the check column.")


if __name__ == "__main__":
    main()
