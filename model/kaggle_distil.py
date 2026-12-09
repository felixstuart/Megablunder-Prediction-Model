"""Distil the final DeBERTa-large ensemble into browser-sized students on Kaggle's GPU.

A Kaggle script (GPU and internet on) with two inputs: the output of the
final-ensemble notebook (kaggle_final.py: models/seed*/) and the data
(real.csv, holdout.csv, the extra training data llm*.csv, tgt*.csv and
pc.csv, and transfer.csv, unlabelled sentences for the teacher to label).
It runs model/distil.py; the students and their 8-bit ONNX exports are left
in /kaggle/working/students.
"""
import glob
import os
import subprocess

BRANCH = "claude/sleepy-mayer-y3y807"


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q onnx onnxruntime onnxscript")
sh(f"rm -rf repo && git clone -q --depth 1 -b {BRANCH} https://github.com/felixstuart/Megablunder-Prediction-Model.git repo")
teachers = sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/seed*/config.json", recursive=True))
files = glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("/kaggle/working/data/*.csv")
by_name = {os.path.basename(p): p for p in files if "/models/" not in p}
extra = sorted(p for n, p in by_name.items() if n.startswith(("llm", "tgt", "pc")))
print("Teachers:", teachers, "\nFiles:", by_name, flush=True)

os.environ["TQDM_DISABLE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sh(f"python repo/model/distil.py --teachers {' '.join(teachers)} --train {by_name['real.csv']} "
   f"--holdout {by_name['holdout.csv']} --extra {' '.join(extra)} --transfer {by_name['transfer.csv']} "
   f"--out /kaggle/working/students 2>&1 | tee /kaggle/working/distil.log")
