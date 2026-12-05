#!/usr/bin/env python3
"""
Generate synthetic Megablunder training data.

Idea: start from sentences that are (almost always) grammatically correct, e.g.
Wikipedia, and use a dependency parser (spaCy) to *insert* one specific error.
Because the rule decides which error it inserts, the label is correct by
construction. The untouched sentence is kept as a NONE example, so the model
also sees "minimal pairs": the same sentence with and without the error.

Every generated row records which rule produced it (the `rule` column), so a
rule that turns out to be unreliable can be dropped without regenerating.

Usage (local text files, one paragraph per line):
    python generate.py --input corpus.txt --per-class 1000 --out synthetic.csv \
        --review review.csv

Usage (Wikipedia from Hugging Face, e.g. on Kaggle with internet enabled):
    python generate.py --hf wikimedia/wikipedia --hf-config 20231101.en \
        --per-class 1000 --out synthetic.csv --review review.csv
"""

import argparse
import csv
import random
import re
import sys
import time
from collections import Counter, defaultdict

import spacy
from lemminflect import getInflection, getLemma

LABELS = ["AGREE", "DM", "MM", "ROS", "PR", "PAR", "FRAG", "CASE", "NONE"]

NOM2ACC = {"i": "me", "he": "him", "she": "her", "we": "us", "they": "them"}
ACC2NOM = {v: k for k, v in NOM2ACC.items()}

SUBORDINATORS = {
    "because", "although", "though", "while", "since", "when", "whenever",
    "if", "unless", "after", "before", "until", "whereas", "once", "as",
}
FIXED_LIMITER_PHRASES = {("just", "the"), ("just", "plain"), ("just", "as"), ("even", "if"), ("even", "though"),
                         ("even", "when"), ("even", "as"), ("even", "so"), ("only", "if")}
LIMITERS = {"only", "just", "almost", "nearly", "merely", "even", "hardly",
            "scarcely", "barely", "simply"}
ROS_BAD_START = {"yet", "so", "also", "thus", "hence", "still", "and", "but", "or",
                 "nor", "for", "then", "instead", "rather"}
CONJ_ADVERBS = ["however", "therefore", "moreover", "consequently",
                "furthermore", "nevertheless", "otherwise", "meanwhile", "then"]

# Subjects whose verb can correctly be singular *or* plural ("a number of
# students are"), so flipping the verb would not reliably create an error.
AMBIGUOUS_NUMBER = {
    "number", "lot", "lots", "majority", "minority", "none", "all", "some",
    "most", "half", "percent", "rest", "variety", "total", "couple", "series",
    "bunch", "plenty", "any", "more", "remainder", "proportion", "share",
    "fraction", "part", "who", "that", "which", "what",
}

BE_FLIP = {"is": "are", "are": "is", "was": "were", "were": "was",
           "has": "have", "have": "has", "does": "do", "do": "does"}

COMPOUND_FILLERS = {
    "i": ["my family", "my friends", "my brother", "my coworkers", "my sister"],
    "we": ["our allies", "our neighbors", "our partners", "our families"],
    "he": ["his brother", "his family", "his colleagues", "his wife"],
    "she": ["her sister", "her family", "her colleagues", "her husband"],
    "they": ["their families", "their allies", "their supporters", "their friends"],
}
# Fillers that keep the verb plural-compatible for a singular subject pronoun
# are only used when the verb form doesn't change with number (past tense,
# modal), see case_rules().


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def inflect(lemma, tag):
    forms = getInflection(lemma, tag=tag)
    return forms[0] if forms else None


def lower_tok(tok):
    """Lower-case a word unless it is a proper noun, 'I', or an acronym."""
    t = tok.text
    if tok.pos_ == "PROPN" or t == "I" or (len(t) > 1 and t.isupper()):
        return t
    return t[0].lower() + t[1:]


def match_case(new, old):
    return new[0].upper() + new[1:] if old[:1].isupper() else new


def pron(word):
    """Pronoun spelling: 'I' is always capitalized, everything else lower case
    (tidy() re-capitalizes the first word of the sentence)."""
    return "I" if word.lower() == "i" else word.lower()


def words(span):
    return sum(1 for t in span if not t.is_punct)


def subtree(tok):
    return tok.left_edge.i, tok.right_edge.i + 1


def tidy(s):
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"([,;])\s*([,.;])", r"\2", s)
    s = re.sub(r"^[,;\s]+", "", s)
    return s[:1].upper() + s[1:] if s else s


class Edit:
    """Token-level editor for a spaCy span. Indices are doc indices."""

    def __init__(self, span):
        self.base = span.start
        # [prefix, text, suffix, whitespace]
        self.t = [["", tok.text, "", tok.whitespace_] for tok in span]

    def _k(self, i):
        return i - self.base

    def replace(self, i, text):
        self.t[self._k(i)][1] = text
        return self

    def delete(self, start, end):
        for i in range(start, end):
            self.t[self._k(i)][1] = ""
            self.t[self._k(i)][0] = ""
            self.t[self._k(i)][2] = ""
        return self

    def insert_before(self, i, text):
        self.t[self._k(i)][0] += text + " "
        return self

    def render(self):
        return tidy("".join(p + x + s + w for p, x, s, w in self.t))


def span_text(doc, start, end, lower_first=False):
    toks = doc[start:end]
    if not len(toks):
        return ""
    out = "".join(t.text_with_ws for t in toks).strip()
    if lower_first:
        out = lower_tok(toks[0]) + out[len(toks[0].text):]
    return out


# Length limits for source sentences, in words. The real worksheet sentences are
# 9 to 35 words (median 21), so very long Wikipedia sentences are skipped.
MIN_WORDS, MAX_WORDS = 8, 30


def is_clean(span):
    txt = span.text.strip()
    if not txt or not (MIN_WORDS <= words(span) <= MAX_WORDS):
        return False
    if not txt[0].isupper() or not txt.endswith(".") or not txt.isascii():
        return False
    if re.search(r'["()\[\];:\n]|--| - |\.\.', txt[:-1]):
        return False
    root = span.root
    if root.pos_ not in ("VERB", "AUX"):
        return False
    if not any(c.dep_ in ("nsubj", "nsubjpass", "expl") for c in root.children):
        return False
    return True


def has_child(tok, *deps):
    return any(c.dep_ in deps for c in tok.children)


# --------------------------------------------------------------------------
# ROS: run-on sentences (comma splices and fused sentences)
# --------------------------------------------------------------------------

def ros_pair(s1, s2):
    """The two halves of a candidate run-on, or None if the pair doesn't fit."""
    if s2 is None or not is_clean(s2) or words(s1) + words(s2) > 40:
        return None
    f = s2[0]
    if f.dep_ == "cc" or f.pos_ in ("CCONJ", "SCONJ") or f.lower_ in CONJ_ADVERBS \
            or f.lower_ in ROS_BAD_START:
        return None
    a = s1.text.strip()[:-1]
    b = s2.text.strip()
    return a, lower_tok(f) + b[len(f.text):]


def ros_rules(s1, s2, rng):
    pair = ros_pair(s1, s2)
    if pair is None:
        return []
    a, b = pair
    adv = rng.choice(CONJ_ADVERBS)
    splice = f"{a}, then {b}" if adv == "then" else f"{a}, {adv}, {b}"
    return [
        (f"{a}, {b}", "ros_comma_splice"),
        (f"{a} {b}", "ros_fused"),
        (splice, "ros_adverb_splice"),
    ]


def ros_contrast_rules(s1, s2, rng):
    """Correctly joined versions of the same pairs, labelled NONE, so the model
    has to learn the punctuation rule instead of keying on transition words."""
    pair = ros_pair(s1, s2)
    if pair is None:
        return []
    a, b = pair
    adv = rng.choice([w for w in CONJ_ADVERBS if w != "then"])
    return [
        (f"{a}; {adv}, {b}", "none_semicolon_join"),
        (f"{a}; {b}", "none_semicolon_join"),
        (f"{a}, and {b}", "none_conjunction_join"),
    ]


# --------------------------------------------------------------------------
# FRAG: sentence fragments
# --------------------------------------------------------------------------

def as_sentence(doc, start, end):
    last = [t for t in doc[start:end] if not t.is_punct]
    if not last or last[-1].pos_ in ("CCONJ", "ADP", "DET", "SCONJ", "PART"):
        return None
    txt = tidy(span_text(doc, start, end))
    txt = txt.rstrip(",;. ")
    return txt + "." if txt else None


def frag_rules(span, rng):
    out = []
    doc = span.doc
    for t in span:
        if t.dep_ != "advcl":
            continue
        a, b = subtree(t)
        if a == span.start and b >= span.end - 1:
            continue
        kids = list(t.children)
        mark = [c for c in kids if c.dep_ == "mark" and c.lower_ in SUBORDINATORS]
        subj = [c for c in kids if c.dep_ in ("nsubj", "nsubjpass")]
        piece = doc[a:b]
        if words(piece) < 4 or len(list(t.subtree)) != b - a:
            continue
        if [x for x in piece if not x.is_punct][-1].pos_ == "AUX":
            continue  # "Though the debt is."
        if mark and subj and piece[0].i == mark[0].i:
            out.append((as_sentence(doc, a, b), "frag_subordinate"))
        elif not mark and not subj and t.tag_ in ("VBG", "VBN") and piece[0].i == t.i:
            out.append((as_sentence(doc, a, b), "frag_participle"))

    root = span.root
    subj = [c for c in root.children if c.dep_ == "nsubj" and c.pos_ in ("NOUN", "PROPN")]
    if subj:
        s = subj[0]
        if any(c.dep_ in ("relcl", "acl") and c.i > s.i for c in s.children):
            a, b = subtree(s)
            if words(doc[a:b]) >= 5:
                out.append((as_sentence(doc, a, b), "frag_relative"))
        if (root.pos_ == "VERB" and root.tag_ in ("VBD", "VBZ", "VBP")
                and not has_child(root, "aux", "auxpass", "neg", "conj")):
            ing = inflect(root.lemma_, "VBG")
            if ing:
                out.append((Edit(span).replace(root.i, ing).render(), "frag_no_verb"))
    return [o for o in out if o[0]]


# --------------------------------------------------------------------------
# CASE: pronoun case
# --------------------------------------------------------------------------

def finite_tokens(v):
    return [v] + [c for c in v.children if c.dep_ in ("aux", "auxpass") and c.i < v.i]


def number_neutral_verb(v):
    """True if the verb form would not change for a plural subject."""
    for t in finite_tokens(v):
        if t.tag_ == "VBZ" or t.lower_ in ("was", "am", "is", "has", "does"):
            return False
    return v.tag_ == "VBD" or any(t.tag_ == "MD" for t in finite_tokens(v))


def case_rules(span, rng):
    out = []
    for t in span:
        lw = t.lower_
        if t.tag_ == "WP" and lw == "who" and t.dep_ == "nsubj":
            out.append((Edit(span).replace(t.i, "whom").render(), "case_who_whom"))
            continue
        if t.tag_ != "PRP":
            continue
        nxt = span.doc[t.i + 1] if t.i + 1 < span.end else None
        prv = span.doc[t.i - 1] if t.i > span.start else None

        # "we Americans" <-> "us Americans"
        if lw in ("we", "us") and nxt is not None and nxt.tag_ in ("NNS", "NNPS"):
            new = "us" if lw == "we" else "we"
            out.append((Edit(span).replace(t.i, new).render(), "case_we_us"))
            continue

        # "taller than I" -> "taller than me", "as wise as he" -> "as wise as him"
        if (lw in NOM2ACC and prv is not None and prv.lower_ in ("than", "as")
                and (nxt is None or nxt.is_punct)):
            out.append((Edit(span).replace(t.i, NOM2ACC[lw]).render(), "case_comparison"))
            continue

        in_compound = (t.dep_ == "conj" and t.head.pos_ in ("PRON", "NOUN", "PROPN")) or \
            any(c.dep_ == "conj" and c.pos_ in ("PRON", "NOUN", "PROPN") for c in t.children)
        if in_compound and (lw in NOM2ACC or lw in ACC2NOM):
            new = pron(NOM2ACC.get(lw) or ACC2NOM[lw])
            out.append((Edit(span).replace(t.i, new).render(), "case_compound_existing"))
            continue

        if t.dep_ == "nsubj" and lw in NOM2ACC:
            v = t.head
            if lw == "they":
                continue  # "they" often means things; "their allies and them" would be nonsense
            if lw == "we" or number_neutral_verb(v):
                filler = rng.choice(COMPOUND_FILLERS[lw])
                acc = NOM2ACC[lw]
                phrase = f"{acc} and {filler}" if rng.random() < 0.6 else f"{filler} and {acc}"
                out.append((Edit(span).replace(t.i, phrase).render(), "case_compound_subject"))
        elif t.dep_ in ("dobj", "pobj", "dative") and lw in ACC2NOM and lw != "them":
            nom = ACC2NOM[lw]
            if lw == "me" and t.dep_ == "pobj" and rng.random() < 0.4:
                phrase = "you and I"
            else:
                phrase = f"{rng.choice(COMPOUND_FILLERS[nom])} and {'I' if nom == 'i' else nom}"
            out.append((Edit(span).replace(t.i, phrase).render(), "case_compound_object"))
    return out


# --------------------------------------------------------------------------
# AGREE: subject-verb and pronoun-antecedent agreement
# --------------------------------------------------------------------------

def agreeing_token(v):
    auxes = [c for c in v.children if c.dep_ in ("aux", "auxpass") and c.i < v.i]
    if auxes:
        a = auxes[0]
        return a if a.lower_ in BE_FLIP else None
    if v.lower_ in BE_FLIP or v.tag_ in ("VBZ", "VBP"):
        return v
    return None


def flip_number(tok):
    lw = tok.lower_
    if lw in BE_FLIP:
        return match_case(BE_FLIP[lw], tok.text)
    if tok.tag_ == "VBZ":
        f = inflect(tok.lemma_, "VBP")
    elif tok.tag_ == "VBP":
        f = inflect(tok.lemma_, "VBZ")
    else:
        return None
    return match_case(f, tok.text) if f else None


def agree_rules(span, rng):
    out = []
    for v in span:
        if v.pos_ not in ("VERB", "AUX"):
            continue
        subjects = [c for c in v.children if c.dep_ in ("nsubj", "nsubjpass")]
        expl = [c for c in v.children if c.dep_ == "expl"]
        tok = agreeing_token(v)
        if tok is None:
            continue
        new = flip_number(tok)
        if not new or new.lower() == tok.lower_:
            continue
        if expl and v.lemma_ == "be":
            attr = [c for c in v.children if c.dep_ in ("attr", "nsubj") and c.lower_ in AMBIGUOUS_NUMBER]
            if attr:
                continue
            out.append((Edit(span).replace(tok.i, new).render(), "agree_there"))
            continue
        if not subjects:
            continue
        s = subjects[0]
        if s.lower_ in ("i", "you") or s.lower_ in AMBIGUOUS_NUMBER or s.pos_ not in ("NOUN", "PROPN", "PRON"):
            continue
        if has_child(s, "conj") or s.i > tok.i:
            continue
        # Expected number of the subject must match the current verb, otherwise
        # the parse (or the source) is unreliable.
        plural_subj = s.tag_ in ("NNS", "NNPS") or s.lower_ in ("we", "they")
        plural_verb = tok.tag_ == "VBP" or tok.lower_ in ("are", "were", "have", "do")
        if plural_subj != plural_verb:
            continue
        intervening = s.right_edge.i > s.i and tok.i - s.i > 2
        rule = "agree_sv_intervening" if intervening else "agree_sv_simple"
        out.append((Edit(span).replace(tok.i, new).render(), rule))

    for t in span:
        if t.tag_ != "PRP$":
            continue
        if t.i == span.start:
            continue  # its antecedent is in an earlier sentence
        if t.lower_ == "its":
            # "their" must not have a plural noun it could correctly point to
            if any(n.tag_ in ("NNS", "NNPS") or n.lower_ in ("they", "we") for n in span if n.i < t.i):
                continue
            out.append((Edit(span).replace(t.i, "their").render(), "agree_pronoun_its"))
        elif t.lower_ == "their":
            # needs a plural common noun earlier in the sentence as antecedent
            earlier = [n for n in span if n.i < t.i and n.tag_ == "NNS"]
            people = [n for n in span if n.i < t.i and n.lower_ in ("they", "we", "people")]
            singular = [n for n in span if n.i < t.i and n.tag_ in ("NN", "NNP")]
            if earlier and not people and not singular:
                out.append((Edit(span).replace(t.i, "its").render(), "agree_pronoun_their"))
    return out


# --------------------------------------------------------------------------
# PAR: faulty parallelism
# --------------------------------------------------------------------------

def is_gerund(t):
    return t.tag_ == "VBG" or (t.tag_ == "NN" and t.lower_.endswith("ing") and len(t) > 5)


def verb_lemma(t):
    if t.tag_ == "VBG":
        return t.lemma_
    lem = getLemma(t.lower_, upos="VERB")
    return lem[0] if lem else None


def par_rules(span, rng):
    out = []
    for t in span:
        if t.dep_ == "conj":
            continue
        conj = sorted(t.conjuncts, key=lambda x: x.i)
        if not conj:
            continue
        items = [t] + conj
        last = items[-1]
        if t.dep_ in ("amod", "compound"):
            continue
        after = span.doc[last.i + 1] if last.i + 1 < span.end else None
        if after is not None and after.pos_ in ("NOUN", "PROPN"):
            continue  # "a strengthening and stabilizing influence": adjectives, not actions
        if all(x.tag_ == "VBG" for x in items) and not any(
                has_child(x, "aux", "auxpass") for x in items):
            lem = verb_lemma(last)
            if lem:
                out.append((Edit(span).replace(last.i, f"to {lem}").render(), "par_gerund_to_inf"))
        elif all(x.tag_ == "VB" for x in items) and any(
                c.lower_ == "to" and c.dep_ == "aux" for c in t.children):
            ing = inflect(last.lemma_, "VBG")
            if ing:
                e = Edit(span).replace(last.i, ing)
                for c in last.children:
                    if c.lower_ == "to" and c.dep_ == "aux":
                        e.delete(c.i, c.i + 1)
                out.append((e.render(), "par_inf_to_gerund"))
        elif (t.pos_ == "VERB" and t.tag_ in ("VBD", "VBZ")
              and all(x.pos_ == "VERB" and x.tag_ == t.tag_ for x in items)
              and not has_child(last, "nsubj", "nsubjpass", "aux", "auxpass")):
            ing = inflect(last.lemma_, "VBG")
            if ing:
                out.append((Edit(span).replace(last.i, ing).render(), "par_verb_to_gerund"))
    return out


# --------------------------------------------------------------------------
# MM: misplaced modifiers
# --------------------------------------------------------------------------

def clause_verb(t):
    for a in t.ancestors:
        if a.pos_ in ("VERB", "AUX") and a.dep_ not in ("amod", "acl"):
            return a
    return None


def mm_rules(span, rng):
    out = []
    doc = span.doc
    for t in span:
        if t.tag_ == "JJ":
            continue  # "a more just system": just = fair
        if (t.lower_ in LIMITERS and t.dep_ in ("advmod", "quantmod", "npadvmod")
                and t.head.pos_ in ("NUM", "NOUN", "PROPN", "ADJ", "ADV", "ADP", "DET", "PRON")):
            nxt = span.doc[t.i + 1].lower_ if t.i + 1 < span.end else ""
            if (t.lower_, nxt) in FIXED_LIMITER_PHRASES or t.lower_ == "even" and t.head.tag_ in ("JJR", "RBR"):
                continue
            v = clause_verb(t)
            if (v is not None and v.i < t.i - 1 and v.lemma_ != "be" and not has_child(v, "expl")
                    and not any(x.is_punct for x in span.doc[v.i:t.i])):
                e = Edit(span).delete(t.i, t.i + 1).insert_before(v.i, lower_tok(t))
                out.append((e.render(), "mm_limiting"))

    root = span.root
    last = span[-1]
    if last.text != ".":
        return out
    after_root = [x for x in span if x.i > root.i and not x.is_punct]
    # the moved phrase lands right after this word, so it must be a noun it
    # can wrongly attach to
    if len(after_root) < 3 or after_root[-1].pos_ not in ("NOUN", "PROPN"):
        return out
    for s in (c for c in root.children if c.dep_ == "nsubj" and c.pos_ in ("NOUN", "PROPN")):
        if any(x.dep_ in ("conj", "cc") for x in s.subtree):
            continue
        for c in s.children:
            if c.i <= s.i:
                continue
            a, b = subtree(c)
            if b > root.i or doc[a - 1].is_punct or doc[b].is_punct:
                continue
            if len(list(c.subtree)) != b - a:
                continue
            phrase = span_text(doc, a, b)
            if "," in phrase:
                continue
            if c.dep_ == "prep" and c.lower_ not in ("of",):
                rule = "mm_prep_moved"
            elif c.dep_ == "relcl" and doc[a].lower_ in ("that", "which", "who", "whom", "whose"):
                rule = "mm_relcl_moved"
            else:
                continue
            e = Edit(span).delete(a, b).insert_before(last.i, " " + phrase)
            out.append((e.render(), rule))
    return out


# --------------------------------------------------------------------------
# DM: dangling modifiers (opening modifier + main clause made passive, so the
# doer of the opening action disappears from the sentence)
# --------------------------------------------------------------------------

def opening_modifier(span, root):
    for c in root.children:
        if c.left_edge.i != span.start or c.dep_ not in ("advcl", "prep"):
            continue
        a, b = subtree(c)
        if b >= len(span.doc) or span.doc[b].text != ",":
            return None
        inner = list(span.doc[a:b])
        if any(x.dep_ in ("nsubj", "nsubjpass") for x in inner):
            return None
        if c.dep_ == "advcl":
            infinitive = c.tag_ == "VB" and any(x.lower_ == "to" for x in c.children)
            if c.tag_ in ("VBG", "VBN") or infinitive:
                return c
        elif c.dep_ == "prep" and c.lower_ in ("after", "before", "while", "upon", "by", "since", "when"):
            if any(x.dep_ == "pcomp" and x.tag_ == "VBG" for x in c.children):
                return c
    return None


def dm_rules(span, rng):
    root = span.root
    if root.pos_ != "VERB":
        return []
    if has_child(root, "auxpass", "neg", "nsubjpass", "expl", "dative", "ccomp", "conj"):
        return []
    auxes = [c for c in root.children if c.dep_ == "aux" and c.i < root.i]
    if len(auxes) > 1:
        return []
    aux = auxes[0] if auxes else None
    if aux is None and root.tag_ not in ("VBD", "VBZ", "VBP"):
        return []
    if aux is not None and not (aux.tag_ == "MD" or aux.lemma_ == "have"):
        return []  # progressive ("is reviewing") or do-support: skip
    opener = opening_modifier(span, root)
    if opener is None:
        return []
    subj = [c for c in root.children if c.dep_ == "nsubj"]
    obj = [c for c in root.children if c.dep_ == "dobj" and c.i > root.i]
    if not subj or not obj:
        return []
    s, o = subj[0], obj[0]
    oa, ob = subtree(opener)
    if any(x.tag_ == "PRP$" or x.dep_ == "poss" for x in span.doc[oa:ob]):
        return []  # "By continuing to surpass her levels": 'her' would lose its antecedent
    if any(c.dep_ == "conj" and c.pos_ in ("NOUN", "PROPN") for c in root.children):
        return []  # a compound object the parser hung on the verb: number would be wrong
    # nothing else may sit before the verb except the opener, its comma,
    # the subject and the auxiliary
    sa, sb = subtree(s)
    verb_start = aux.i if aux is not None else root.i
    if sa != ob + 1 or sb != verb_start:
        return []
    if aux is not None and aux.i + 1 != root.i:
        return []
    doc = span.doc
    a, b = subtree(o)
    if o.tag_ == "PRP":
        if o.lower_ not in ACC2NOM and o.lower_ not in ("it", "you"):
            return []
        obj_text = pron(ACC2NOM.get(o.lower_, o.lower_))
    else:
        obj_text = span_text(doc, a, b, lower_first=True)
    plural = o.tag_ in ("NNS", "NNPS") or o.lower_ in ("them", "us") or has_child(o, "conj")
    if root.lemma_ in ("have", "get", "lack", "want", "need"):
        return []  # no sensible passive: "stronger enforcement must be had"
    vbn = inflect(root.lemma_, "VBN")
    if not vbn:
        return []
    if aux is not None and aux.tag_ == "MD":
        verb = f"{aux.lower_} be {vbn}"
    elif aux is not None:  # have / has / had
        have = "had" if aux.lower_ == "had" else ("have" if plural else "has")
        verb = f"{have} been {vbn}"
    elif root.tag_ == "VBD":
        verb = f"{'were' if plural else 'was'} {vbn}"
    else:
        verb = f"{'are' if plural else 'is'} {vbn}"
    e = Edit(span).delete(sa, sb).delete(a, b)
    if aux is not None:
        e.delete(aux.i, aux.i + 1)
    e.replace(root.i, f"{obj_text} {verb}")
    return [(e.render(), "dm_passive")]


# --------------------------------------------------------------------------
# PR: pronoun reference (a pronoun with two or more possible antecedents)
# --------------------------------------------------------------------------

def pr_rules(span, rng):
    """A subject pronoun in a later clause with two or more possible
    antecedents: "When the truck hit the car, it was damaged." Only subjects
    are replaced, so the sentence stays grammatical and doesn't end in "it."."""
    out = []
    nouns = [t for t in span if t.pos_ == "NOUN" and t.tag_ in ("NN", "NNS")]
    for n in nouns:
        if n.dep_ not in ("nsubj", "nsubjpass"):
            continue
        # the main-clause subject only counts when a clause comes before it
        # ("When the truck hit the car, it ..."), so earlier nouns are candidates
        if n.head == span.root and not any(x.dep_ in ("advcl", "ccomp") for x in span if x.i < n.i):
            continue
        if any(c.i > n.i for c in n.children):
            continue
        if not any(c.dep_ == "det" and c.lower_ in ("the", "this", "that", "these", "those")
                   for c in n.children):
            continue
        a = n.left_edge.i
        if a == span.start:
            continue
        cands = {m.lemma_ for m in nouns if m.i < a and m.tag_ == n.tag_ and m.lemma_ != n.lemma_}
        if len(cands) < 2:
            continue
        first = min(m.i for m in nouns if m.i < a and m.tag_ == n.tag_)
        if not any(x.pos_ in ("VERB", "AUX") for x in span.doc[first:a]):
            continue
        pron = "they" if n.tag_ == "NNS" else "it"
        e = Edit(span).delete(a, n.i).replace(n.i, pron)
        out.append((e.render(), "pr_ambiguous_subject"))
    return out


# Nouns that sum up the previous clause ("This decision ..."). Dropping one
# leaves a vague "this"/"which"; dropping an actor ("This Government ...")
# would leave nonsense instead.
SUMMARY_NOUNS = {
    "decision", "change", "increase", "decrease", "rise", "decline", "drop", "cut",
    "problem", "situation", "trend", "fact", "approach", "development", "action",
    "step", "effort", "failure", "success", "shift", "growth", "reduction", "loss",
    "process", "result", "practice", "condition", "delay", "idea", "move", "measure",
    "policy", "arrangement", "agreement", "expansion", "improvement", "gain", "outcome",
    "pattern", "tendency", "difference", "imbalance", "gap", "shortage", "surplus",
    "deficit", "conflict", "crisis", "event", "experience", "progress", "achievement",
}


def pr_pair_rules(s1, s2, rng):
    """Vague 'this' / 'which' pointing at a whole idea, built from two sentences
    where the second opens with "This decision ...": the noun is dropped so the
    pronoun refers to nothing in particular."""
    if s2 is None or not is_clean(s2) or words(s1) + words(s2) > 40:
        return []
    root = s2.root
    subj = [c for c in root.children if c.dep_ in ("nsubj", "nsubjpass")]
    if not subj:
        return []
    n = subj[0]
    det = [c for c in n.children if c.dep_ == "det" and c.lower_ == "this"]
    if not det or det[0].i != s2.start or n.left_edge.i != s2.start or any(c.i > n.i for c in n.children):
        return []
    if n.tag_ != "NN" or n.lemma_ not in SUMMARY_NOUNS or any(t.lemma_ == n.lemma_ for t in s1):
        return []  # the noun is named in the first sentence, so the pronoun isn't vague
    rest = span_text(s2.doc, n.i + 1, s2.end)
    a = s1.text.strip()[:-1]
    return [(f"{a}, which {rest}", "pr_vague_which"), (f"{a}, and this {rest}", "pr_vague_this")]


SENTENCE_RULES = {
    "FRAG": frag_rules,
    "CASE": case_rules,
    "AGREE": agree_rules,
    "PAR": par_rules,
    "MM": mm_rules,
    "DM": dm_rules,
    "PR": pr_rules,
}


# --------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------

def iter_paragraphs(args):
    if args.hf:
        from datasets import load_dataset
        ds = load_dataset(args.hf, args.hf_config, split=args.hf_split, streaming=True)
        for row in ds:
            for para in row[args.hf_field].split("\n"):
                if len(para) > 100:
                    yield para.strip()
    else:
        for path in args.input:
            with open(path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if len(line) > 40:
                        yield line


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

# Easy rules that are capped at this share of their class, so the harder
# versions of the same error (which the hard test set is full of) get room.
RULE_CAPS = {
    "ros_adverb_splice": 0.25,
    "none_semicolon_join": 0.15,
    "none_conjunction_join": 0.1,
    "agree_sv_simple": 0.35,
    "case_compound_subject": 0.5,
    "frag_no_verb": 0.35,
    "mm_prep_moved": 0.5,
}


def pick(cands, rule_counts, rng, per_class):
    """Prefer the least-used rule so one easy rule can't dominate a class."""
    cands = [c for c in cands
             if rule_counts[c[1]] < RULE_CAPS.get(c[1], 1.0) * per_class]
    if not cands:
        return None
    rng.shuffle(cands)
    return min(cands, key=lambda c: rule_counts[c[1]])


def main():
    global MIN_WORDS, MAX_WORDS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="*", default=[], help="plain-text files, one paragraph per line")
    ap.add_argument("--hf", help="Hugging Face dataset name, e.g. wikimedia/wikipedia")
    ap.add_argument("--hf-config", default=None)
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--hf-field", default="text")
    ap.add_argument("--spacy-model", default="en_core_web_sm",
                    help="en_core_web_sm is fast; en_core_web_trf parses more accurately")
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--max-paragraphs", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="stop after this long even if some classes aren't full (DM fills slowest)")
    ap.add_argument("--min-words", type=int, default=MIN_WORDS, help="shortest source sentence to use")
    ap.add_argument("--max-words", type=int, default=MAX_WORDS,
                    help="longest source sentence to use (joined pairs are capped at 40 words)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--review", help="also write a CSV sample for hand checking")
    ap.add_argument("--review-per-rule", type=int, default=15)
    args = ap.parse_args()
    MIN_WORDS, MAX_WORDS = args.min_words, args.max_words
    if not args.input and not args.hf:
        ap.error("give --input files or --hf dataset")

    rng = random.Random(args.seed)
    nlp = spacy.load(args.spacy_model, disable=["ner"])

    counts = Counter()
    rule_counts = Counter()
    rows = []
    n_par = n_sent = 0

    def add(text, label, rule, source):
        if not text or text == source or "  " in text:
            return False
        rows.append({"text": text, "label": label, "rule": rule, "source": source})
        counts[label] += 1
        rule_counts[rule] += 1
        return True

    t0 = time.time()
    for doc in nlp.pipe(iter_paragraphs(args), batch_size=64):
        n_par += 1
        sents = list(doc.sents)
        for k, s in enumerate(sents):
            if not is_clean(s):
                continue
            n_sent += 1
            src = s.text.strip()
            labels = list(SENTENCE_RULES)
            rng.shuffle(labels)
            for label in labels:
                if counts[label] >= args.per_class:
                    continue
                try:
                    c = pick(SENTENCE_RULES[label](s, rng), rule_counts, rng, args.per_class)
                except Exception as exc:  # a strange parse should never kill the run
                    print(f"[warn] {label} rule failed on: {src!r}: {exc}", file=sys.stderr)
                    continue
                if c:
                    add(c[0], label, c[1], src)
            nxt = sents[k + 1] if k + 1 < len(sents) else None
            pair_src = src + " " + nxt.text.strip() if nxt is not None else ""
            for label, fn in (("ROS", ros_rules), ("PR", pr_pair_rules), ("NONE", ros_contrast_rules)):
                if nxt is None or counts[label] >= args.per_class:
                    continue
                c = pick(fn(s, nxt, rng), rule_counts, rng, args.per_class)
                if c:
                    add(c[0], label, c[1], pair_src)
            if counts["NONE"] < args.per_class:
                add(src, "NONE", "none_original", "")
        if n_par % 2000 == 0:
            print(f"{n_par} paragraphs, {n_sent} clean sentences: {dict(counts)}", file=sys.stderr)
        if all(counts[l] >= args.per_class for l in LABELS):
            break
        if args.max_paragraphs and n_par >= args.max_paragraphs:
            break
        if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
            print(f"Time limit reached after {n_par} paragraphs", file=sys.stderr)
            break

    rng.shuffle(rows)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label", "rule", "source"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nRead {n_par} paragraphs / {n_sent} clean sentences. Wrote {len(rows)} rows to {args.out}")
    print("Per class:", {l: counts[l] for l in LABELS})
    by_label = defaultdict(list)
    for r, n in sorted(rule_counts.items()):
        by_label[r.split("_")[0].upper()].append(f"{r}={n}")
    for l in LABELS:
        print(f"  {l:6s} {', '.join(by_label.get(l, []))}")

    if args.review:
        per_rule = defaultdict(list)
        for r in rows:
            per_rule[r["rule"]].append(r)
        with open(args.review, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["ok", "label", "rule", "text", "source"])
            w.writeheader()
            for rule in sorted(per_rule):
                for r in per_rule[rule][: args.review_per_rule]:
                    w.writerow({"ok": "", **r})
        print(f"Review sample written to {args.review} (fill the 'ok' column with y/n)")


if __name__ == "__main__":
    main()
