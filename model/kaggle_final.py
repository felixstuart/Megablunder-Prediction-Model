"""Train the final DeBERTa-large ensemble on Kaggle's GPU and score it on the held-out sentences.

A Kaggle script (GPU and internet on). Its input is a dataset (or the folder
/kaggle/working/data, for data packed into the script) holding the real
training sentences (real.csv), the held-out real sentences (holdout.csv) and
the extra training data (llm*.csv, tgt*.csv, pc.csv). It runs
model/final_ensemble.py; the members and the soft labels for distillation
are left in /kaggle/working/models.
"""
import glob
import os
import subprocess

BRANCH = "claude/sleepy-mayer-y3y807"


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"rm -rf repo && git clone -q --depth 1 -b {BRANCH} https://github.com/felixstuart/Megablunder-Prediction-Model.git repo")
files = glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("/kaggle/working/data/*.csv")
by_name = {os.path.basename(p): p for p in files}
extra = sorted(p for n, p in by_name.items() if n.startswith(("llm", "tgt", "pc")))
print("Files:", files, flush=True)

os.environ["TQDM_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sh(f"python repo/model/final_ensemble.py --train {by_name['real.csv']} --holdout {by_name['holdout.csv']} "
   f"--extra {' '.join(extra)} --model microsoft/deberta-v3-large --lr 1e-5 --steps 1500 --seeds 3 "
   f"--save /kaggle/working/models 2>&1 | tee /kaggle/working/final.log")
