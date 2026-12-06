# Synthetic Megablunder generator

`generate.py` makes training data by taking grammatically correct sentences (e.g. from Wikipedia) and inserting one Megablunder with a rule based on spaCy's dependency parse. The rule decides which error is inserted, so the label is right by construction, as long as the rule did what it was meant to. That's why the generated sentences still need checking (see below).

The original sentence is also kept as a `NONE` example. The model then sees the same sentence with and without each error, which pushes it to learn the error itself instead of the topic or writing style.

## Rules

| Label | Rule (`rule` column) | What it does |
|---|---|---|
| ROS | `ros_comma_splice`, `ros_fused`, `ros_adverb_splice` | Joins two short neighbouring sentences with a comma, with nothing, or with ", however," |
| FRAG | `frag_subordinate` | Pulls out a dependent clause on its own: "Because the budget was cut." |
| | `frag_participle` | Pulls out a participle phrase: "Making demands on the economy." |
| | `frag_relative` | Keeps only the subject and its modifiers: "The budget which I shall submit to you." |
| | `frag_no_verb` | Turns the main verb into an -ing form: "The committee approving the plan." |
| CASE | `case_compound_subject` | "We must act" → "Us and our allies must act" |
| | `case_compound_object` | "judge us" → "judge our allies and we", "for me" → "for you and I" |
| | `case_comparison` | "taller than I" → "taller than me" |
| | `case_who_whom`, `case_we_us`, `case_compound_existing` | "groups who will" → "groups whom will", etc. |
| AGREE | `agree_sv_intervening` | Flips the verb when a phrase sits between subject and verb: "The array of variables suggest" |
| | `agree_sv_simple`, `agree_there` | Flips the verb next to its subject, or after "there is/are" |
| | `agree_pronoun_its`, `agree_pronoun_their` | "the Commission ... its" → "their" (and the reverse) |
| PAR | `par_gerund_to_inf`, `par_inf_to_gerund` | "swimming, running, and biking" → "... and to bike" (and the reverse) |
| | `par_verb_to_gerund` | "invites recessions, depresses revenues, and causes deficits" → "... and causing deficits" |
| MM | `mm_limiting` | Moves only/almost/nearly/just in front of the verb: "ate only two" → "only ate two" |
| | `mm_prep_moved`, `mm_relcl_moved` | Moves a phrase describing the subject to the end, next to the wrong noun: "The war in Vietnam is not like other wars" → "The war is not like other wars in Vietnam" |
| DM | `dm_passive` | Opening modifier + main clause made passive, so the doer disappears: "To speed justice, I propose an increase" → "To speed justice, an increase is proposed" |
| PR | `pr_ambiguous_subject` | Replaces the subject of a later clause with it/they when two or more earlier nouns could be its antecedent: "When the truck hit the car, it was damaged" |
| | `pr_vague_this`, `pr_vague_which` | Joins two sentences where the second opens with a summing-up noun ("This decision ...") and drops the noun: "..., which angered voters" |
| NONE | `none_original` | The untouched source sentence |
| | `none_semicolon_join`, `none_conjunction_join` | The same sentence pairs the ROS rules use, joined *correctly* ("; however,", "; ", ", and"), so the model can't treat every transition word or long two-clause sentence as a run-on |

Some rules are capped at a share of their class (`RULE_CAPS` in `generate.py`) so that easy variants, like a verb flipped right next to its subject, don't crowd out the harder ones the hard test set is full of.

DM is the rarest: it needs a sentence that opens with a modifier and has a simple active main clause. Expect far fewer DM rows than the other classes unless the corpus is large.

## Running it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

With Simple English Wikipedia as the source (its short, plain sentences are closer to worksheet sentences than regular Wikipedia's):

```bash
python generate.py --hf wikimedia/wikipedia --hf-config 20231101.simple \
    --per-class 1000 --out synthetic.csv --review review.csv
```

From any plain-text file (one paragraph per line):

```bash
python generate.py --input corpus.txt --per-class 1000 --out synthetic.csv --review review.csv
```

Source sentences are limited to 8–30 words (`--min-words`, `--max-words`); the real worksheet sentences are 9–35 words, median 21. `--max-minutes 40` stops after 40 minutes even if some classes (usually DM) aren't full. `--spacy-model en_core_web_trf` (after `python -m spacy download en_core_web_trf`) parses more accurately, so fewer rules misfire, but it's much slower without a GPU.

## Questions from the Megablunder Problem Creator

`problem_creator.py` is a second source of training data. [Isaac Wu's Megablunder Problem Creator](https://github.com/isaacwu2000/Megablunder-Problem-Creator) uses Gemini to write SAT-style Megablunder questions: a sentence with four underlined parts and an answer letter. Its `problems/all_problems.csv` has about 570 AI-written questions, roughly 60 per error type, in the same long, formal style as the hard test set. The hard test set is that repo's hand-written examples.

The script strips the underlining and letters and keeps the error type as the label. It leaves out the hand-written questions so the hard set stays unseen, and `--exclude` removes anything that is also in your real data:

```bash
git clone --depth 1 https://github.com/isaacwu2000/Megablunder-Problem-Creator pc
python problem_creator.py --input pc/problems/all_problems.csv --out problem_creator.csv --exclude ../megablunders.csv
```

The questions aren't copied into this repository, because that repo has no license. Answer (A) means "no error in the underlined parts", so a few `NONE` rows have an error somewhere that wasn't underlined. Those rows get the rule `pc_none`, and putting it in `DROP_RULES` removes them.

## Reworded copies of the real sentences

`augment.py` makes a third kind of training data: copies of the real sentences with a few words changed. A masked language model (RoBERTa) suggests replacements for blanked-out words, so "By dredging the beds with giant scoops, the local oyster population..." can become "By dredging the beds with large scoops, the European oyster population...". The error stays, so the copy keeps the original's label, and it has the same style as the real data.

To keep the error intact, it only replaces nouns and adjectives, never names, and only with a word of the same form (a singular noun stays singular). For dangling and misplaced modifiers it only replaces adjectives, because changing a noun can fix the error: in "Walking down the street, the dog was barking", swapping "dog" for "man" makes the sentence correct.

```bash
python augment.py --input ../megablunders.csv --out augmented.csv --per-sentence 5
```

Each row records the sentence it came from. Set `AUGMENTED_DATA = "augmented.csv"` in `model_v2.ipynb`, and training uses only the copies of sentences in its training split, so no reworded test sentence ends up in training. A wrong label in the real data is copied too, so it helps to check those labels first.

## Checking the output

`--review review.csv` writes up to 15 random rows per rule with an empty `ok` column. Fill in `y`/`n`. A rule that gets many `n`s goes into `DROP_RULES` in `model/model_v2.ipynb`, which removes all of its rows without regenerating.

`review_sample.csv` is a first sample generated from US State of the Union addresses (public domain), useful for checking the rules before a full run. It was reviewed once; the rules that produced bad sentences were fixed or tightened (see the git history). The source text has some OCR typos ("respon sibility", "whi ch"), which Wikipedia won't have.
