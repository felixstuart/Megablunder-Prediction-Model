"""Check sentences written by a language model and turn them into training data.

Each error sentence must come with its correction and the exact wrong words:
    {"label": "CASE", "text": "...", "error": "between you and I", "corrected": "..."}
and each correct sentence with what it might be mistaken for:
    {"label": "NONE", "text": "...", "trap": "MM", "why": "..."}

A sentence is dropped when:
- the wrong words aren't in it, or the correction is the same sentence
- the correction changes words far from the marked error (so the error is
  probably somewhere else, or the sentence has two), or rewrites more than
  half of the sentence
- for a misplaced modifier, the correction does more than move words (a
  relative clause after the wrong noun is labelled PR, and may also be fixed
  by only moving words); for a
  dangling modifier, it changes the dangling phrase (the fix belongs in the
  main clause)
- it is a near-copy of a real or hard-set sentence, or of another generated one

These checks catch the problem found in the ChatGPT rewrites in the real data:
a sentence whose error was "fixed" while it kept its label has no correction
that differs only at a marked error. They can't prove a label right, so read a
sample too (--sample writes one).

    python check_generated.py gen/*.jsonl --out llm.csv --exclude ../megablunders.csv --sample review.csv
"""
import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter

import pandas as pd

LABELS = ["AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"]
WINDOW = 4  # words a change may be from the marked error


def words(s):
    return re.findall(r"\w+|[^\w\s]", s)


def norm(s):
    return " ".join(w.lower() for w in words(s))


def near_copy(a, b):
    """True if two normalised sentences are near-copies of each other."""
    wa, wb = set(a.split()), set(b.split())
    if len(wa & wb) < 0.5 * min(len(wa), len(wb)):  # cheap test first: most pairs share few words
        return False
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio() > 0.8


def check(row):
    """Return None if the row is fine, else the reason it is dropped."""
    label, text = row.get("label"), str(row.get("text", "")).strip()
    if label not in LABELS:
        return "unknown label"
    if len(text.split()) < 6:
        return "too short"
    if label == "NONE":
        return None if row.get("why") else "no explanation"
    error, fixed = str(row.get("error", "")).strip(), str(row.get("corrected", "")).strip()
    if not error or error not in text:
        return "marked error not in sentence"
    if not fixed or norm(fixed) == norm(text):
        return "correction is the same sentence"
    a, b = words(text), words(fixed)
    if label == "DM":
        # fixed by rewriting the main clause: the dangling phrase itself stays
        return None if error in fixed else "DM correction changes the dangling phrase"
    # fixed by moving the modifier: the same words, give or take two, in another order
    wa = Counter(w.lower() for w in a if w.isalnum())
    wb = Counter(w.lower() for w in b if w.isalnum())
    moved = sum(((wa - wb) + (wb - wa)).values()) <= 2
    if label == "MM":
        return None if moved else "MM correction does more than move words"
    if label == "PR" and moved:
        # a relative clause after the wrong noun (PR here) is fixed by moving it
        return None
    ops = [op for op in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if op[0] != "equal"]
    changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
    if changed > 0.5 * len(a):
        return "correction rewrites most of the sentence"
    if label != "FRAG":  # a fragment is often fixed at its end, far from where it starts
        start = len(words(text[:text.index(error)]))
        end = start + len(words(error))
        for _, i1, i2, _, _ in ops:
            if i2 < start - WINDOW or i1 > end + WINDOW:
                return "correction changes words away from the marked error"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="JSON Lines files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="CSVs (text column) to keep apart from")
    ap.add_argument("--sample", help="also write this many-per-class sample for reading: path")
    ap.add_argument("--per-class", type=int, default=4, help="sample size per class")
    args = ap.parse_args()

    rows = []
    for path in args.files:
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"{path}:{n}: not JSON, skipped", file=sys.stderr)

    others = [norm(t) for p in args.exclude for t in pd.read_csv(p)["text"].dropna().astype(str)]
    kept, dropped, seen = [], {}, []
    for r in rows:
        reason = check(r)
        if reason is None:
            n = norm(r["text"])
            if any(near_copy(n, o) for o in others + seen):
                reason = "near-copy of another sentence"
            else:
                seen.append(n)
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            kept.append(r)

    out = pd.DataFrame([{"text": r["text"].strip(), "label": r["label"], "rule": f"llm_{r['label'].lower()}",
                         "source": "llm", "error": r.get("error", ""), "corrected": r.get("corrected", ""),
                         "note": r.get("why", "")} for r in kept])
    out.to_csv(args.out, index=False)
    print(f"Kept {len(out)} of {len(rows)}; dropped: {dropped or 'none'}")
    print(out["label"].value_counts().reindex(LABELS).fillna(0).astype(int).to_dict())

    if args.sample:
        rng = random.Random(0)
        parts = [g.sample(min(len(g), args.per_class), random_state=rng.randint(0, 9999))
                 for _, g in out.groupby("label")]
        sample = pd.concat(parts)[["label", "text", "error", "corrected", "note"]]
        sample["your_verdict"] = ""
        sample.to_csv(args.sample, index=False)
        print(f"Wrote {len(sample)} sentences to read to {args.sample}")


if __name__ == "__main__":
    main()
