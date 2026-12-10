"""Publish the full-size classifier as a private Hugging Face Space.

Copies app.py and the three ensemble members (the models/ folder that
final_ensemble.py --save writes: seed0/, seed1/, seed2/) into a Gradio Space.
The Space is private: only you can open it until you make it public in its
settings on Hugging Face.

    pip install huggingface_hub && huggingface-cli login
    python deploy.py path/to/models felixstuart/megablunders-large
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

FRONT_MATTER = """---
title: Megablunder Classifier (full size)
emoji: ✏️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: {version}
app_file: app.py
pinned: false
license: mit
short_description: Names the Megablunder in a sentence (DeBERTa-large ensemble)
---

Type a sentence and the model names its Megablunder (a dangling modifier, run-on, pronoun case error, ...).
Three DeBERTa-v3-large models, averaged.

Code: https://github.com/felixstuart/Megablunder-Prediction-Model
"""


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    models, space = Path(sys.argv[1]), sys.argv[2]
    members = sorted(models.glob("seed*"))
    assert members, f"no seed*/ folders in {models}"
    here = Path(__file__).parent
    version = "6.33.0"

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=FRONT_MATTER.format(version=version).encode(), path_in_repo="README.md",
                    repo_id=space, repo_type="space")
    for f in ("app.py", "requirements.txt"):
        api.upload_file(path_or_fileobj=str(here / f), path_in_repo=f, repo_id=space, repo_type="space")
    for m in members:
        api.upload_folder(folder_path=str(m), path_in_repo=f"models/{m.name}", repo_id=space, repo_type="space")
    print(f"Deployed to https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
