"""Make reworded copies of the real sentences, keeping each one's error.

A masked language model (RoBERTa) fills in blanked-out words: "Walking down
the street, the dog was barking" can become "Walking down the road, the dog
was barking". The error, and so the label, stays the same, so the copies
match the style of the real data better than sentences built from Wikipedia.

Only words that can't change the error are replaced:
- nouns and adjectives, never verbs, pronouns or function words, and never
  names (pronoun errors depend on them)
- a replacement must have the same part of speech and form as the original
  (a singular noun stays singular, so agreement errors survive)
- for dangling and misplaced modifiers (DM, MM) only adjectives: whether a
  modifier dangles depends on which noun it attaches to ("Walking down the
  street, the man was barking" would no longer be wrong)

Each output row records the sentence it came from (`original`), so training
can use only the copies of sentences in its training split: model_v2.ipynb
does this with AUGMENTED_DATA.

Usage:
    python augment.py --input megablunders.csv --out augmented.csv --per-sentence 5
"""
import argparse
import random

import pandas as pd
import spacy
from transformers import pipeline

NOUN_ADJ = {"NN", "NNS", "JJ"}
ALLOWED = {"DM": {"JJ"}, "MM": {"JJ"}}  # every other label: NOUN_ADJ


def eligible(doc, label):
    tags = ALLOWED.get(label, NOUN_ADJ)
    return [t.i for t in doc
            if t.tag_ in tags and t.is_alpha and not t.is_stop and not t.ent_type_ and len(t.text) > 2]


def fix_article(words, i):
    """'a' / 'an' before a replaced word"""
    if i > 0 and words[i - 1].lower() in ("a", "an"):
        an = words[i][0].lower() in "aeiou"
        art = "an" if an else "a"
        words[i - 1] = art.capitalize() if words[i - 1][0].isupper() else art


def variant(text, label, nlp, fill, rng, max_swaps):
    doc = nlp(text)
    positions = eligible(doc, label)
    if not positions:
        return None
    rng.shuffle(positions)
    words = [t.text for t in doc]
    spaces = [t.whitespace_ for t in doc]
    tags = [t.tag_ for t in doc]
    lemmas = [t.lemma_.lower() for t in doc]
    swapped = 0
    for i in positions[:max_swaps]:
        masked = "".join(w + s for w, s in zip(words[:i] + [fill.tokenizer.mask_token] + words[i + 1:], spaces))
        options = []
        for c in fill(masked, top_k=15):
            w = c["token_str"].strip()
            if not w.isalpha() or w.lower() in (words[i].lower(), lemmas[i]) or nlp.vocab[w].is_stop:
                continue
            trial = words[:i] + [w] + words[i + 1:]
            new = nlp("".join(x + s for x, s in zip(trial, spaces)))
            # same tokenisation and same tag at this position, so the grammar around it is unchanged
            if len(new) == len(words) and new[i].tag_ == tags[i] and new[i].lemma_.lower() != lemmas[i]:
                options.append((w, c["score"]))
        if options:
            w = rng.choices([o[0] for o in options], weights=[o[1] for o in options])[0]
            if words[i][0].isupper():
                w = w.capitalize()
            words[i] = w
            fix_article(words, i)
            swapped += 1
    return "".join(w + s for w, s in zip(words, spaces)) if swapped else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="CSV with text and label columns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-sentence", type=int, default=5, help="copies to try to make of each sentence")
    ap.add_argument("--max-swaps", type=int, default=3, help="words replaced per copy, at most")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    nlp = spacy.load("en_core_web_sm")
    fill = pipeline("fill-mask", model=args.model)
    real = pd.read_csv(args.input)[["text", "label"]].dropna().drop_duplicates("text")
    real["label"] = real["label"].astype(str).str.strip().str.upper()

    rows = []
    for text, label in zip(real["text"].astype(str).str.strip(), real["label"]):
        seen = {text}
        for _ in range(args.per_sentence * 2):  # a few extra tries, since copies can repeat
            if len(seen) > args.per_sentence:
                break
            v = variant(text, label, nlp, fill, rng, args.max_swaps)
            if v and v not in seen:
                seen.add(v)
                rows.append({"text": v, "label": label, "rule": "augment_mlm", "source": "augmented",
                             "original": text})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} copies of {out['original'].nunique()} of {len(real)} sentences to {args.out}")
    print(out["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
