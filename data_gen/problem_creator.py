"""Turn Isaac Wu's Megablunder Problem Creator questions into labelled sentences.

https://github.com/isaacwu2000/Megablunder-Problem-Creator generates SAT-style
questions with Gemini: a sentence with four underlined parts, (B) to (E), and
answer (A) for "no error". Its `problems/all_problems.csv` has about 580 of them,
written in the same long, school-test style as the hard test set (which was
taken from that repo's hand-written examples).

This script removes the underlining and the letters and keeps the error type as
the label:

    "[Showcasing] (B) a rare Ming Dynasty manuscript ..."  ->  "Showcasing a rare Ming Dynasty manuscript ..."  MM

The hand-written ("Human") questions are left out, because they are the hard
test set. The questions are not copied into this repository; clone the repo
and point --input at its CSV:

    git clone --depth 1 https://github.com/isaacwu2000/Megablunder-Problem-Creator pc
    python problem_creator.py --input pc/problems/all_problems.csv --out problem_creator.csv

Caveat: answer (A) means "no error in the underlined parts", not "no error
anywhere", so a few NONE rows contain an error that wasn't underlined. They get
their own rule, `pc_none`, so they can be dropped with DROP_RULES.
"""
import argparse
import re

import pandas as pd

LABEL_MAP = {"A": "NONE", "No Error": "NONE", "NONE": "NONE", "AGR": "AGREE"}
LABELS = {"AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"}


def clean(problem):
    text = re.sub(r"\s*\([A-E]\)", "", problem)  # answer letters
    text = text.replace("[", "").replace("]", "")  # underlining
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def normalise(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def convert(df):
    df = df[df["source"] != "Human"].copy()
    df["text"] = df["problem"].map(clean)
    df["label"] = df["category"].map(lambda c: LABEL_MAP.get(c, c))
    df = df[df["label"].isin(LABELS)]
    df["rule"] = df.apply(lambda r: "pc_none" if r["label"] == "NONE" else f"pc_{r['difficulty']}", axis=1)
    df["source"] = "problem_creator"
    df = df.loc[~df["text"].map(normalise).duplicated()]
    return df[["text", "label", "rule", "source"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="all_problems.csv from the Problem Creator repo")
    ap.add_argument("--out", default="problem_creator.csv")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="CSVs with a text column (e.g. your real data) whose sentences must not appear in the output")
    args = ap.parse_args()

    out = convert(pd.read_csv(args.input))
    banned = set()
    for path in args.exclude:
        banned |= set(pd.read_csv(path)["text"].map(normalise))
    if banned:
        before = len(out)
        out = out[~out["text"].map(normalise).isin(banned)]
        print(f"Removed {before - len(out)} sentences that are also in {', '.join(args.exclude)}")

    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} sentences to {args.out}")
    print(out["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
