"""Score a bigger model on Kaggle's GPU, the same way label_check.py scores ELECTRA-small.

A Kaggle script (GPU and internet on). Its input is a dataset (or the folder
/kaggle/working/data, for data packed into the script) holding:
- the real sentences with a `group` column (real.csv)
- the checked generated sentences (llm*.csv), targeted ones for the classes
  the model gets wrong (tgt*.csv) and Isaac's converted questions (pc.csv)

It runs model/label_check.py for each setting below: 5-fold held-out accuracy
on the real sentences, averaged over 2 splits, with a sentence and its rewrite
always in the same part. ELECTRA-small scores 74.7% this way at 1,500 steps on
the same data, so the numbers compare directly.
"""
import glob
import os
import subprocess

BRANCH = "claude/sleepy-mayer-y3y807"
STEPS = 1500
RUNS = {
    # name: (Hugging Face id, learning rate, extra files by name prefix)
    "deberta_base_2e-5": ("microsoft/deberta-v3-base", 2e-5, ("llm", "pc")),
    "deberta_base_2e-5_tgt": ("microsoft/deberta-v3-base", 2e-5, ("llm", "tgt", "pc")),
}


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"rm -rf repo && git clone -q --depth 1 -b {BRANCH} https://github.com/felixstuart/Megablunder-Prediction-Model.git repo")
files = glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("/kaggle/working/data/*.csv")
real = next(p for p in files if os.path.basename(p) == "real.csv")
print("Real:", real, "\nFiles:", files, flush=True)

os.environ["TQDM_DISABLE"] = "1"  # keep progress bars out of the log
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one GPU, so a step is 8 sentences as on the CPU
for name, (model, lr, prefixes) in RUNS.items():
    extra = sorted(p for p in files if p != real and os.path.basename(p).startswith(prefixes))
    sh(f"python repo/model/label_check.py --input {real} --extra {' '.join(extra)} --steps {STEPS} "
       f"--repeats 2 --model {model} --lr {lr} --out /kaggle/working/{name}_doubts.csv "
       f"2>&1 | tee /kaggle/working/{name}.log")
sh("grep -H 'Accuracy of the held-out' /kaggle/working/*.log")
