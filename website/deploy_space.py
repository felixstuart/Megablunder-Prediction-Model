"""Publish the built website as a free static Hugging Face Space.

The site has no server: the model runs in the visitor's browser and is
downloaded from the Hugging Face model repo named by VITE_MODEL_ID (default
felixstuart/megablunders), so a static Space is all it needs.

    npm run build
    pip install huggingface_hub && huggingface-cli login
    python deploy_space.py felixstuart/megablunders
"""
import sys
import tempfile
import shutil
from pathlib import Path

from huggingface_hub import HfApi

FRONT_MATTER = """---
title: Megablunder Classifier
emoji: ✏️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Finds the Megablunder in a sentence, in your browser
---

Type a sentence and the model names its Megablunder (a dangling modifier, run-on, pronoun case error, ...).
It runs entirely in your browser with [Transformers.js](https://huggingface.co/docs/transformers.js).

Code: https://github.com/felixstuart/Megablunder-Prediction-Model
"""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    space = sys.argv[1]
    dist = Path(__file__).parent / "dist"
    assert (dist / "index.html").exists(), "run `npm run build` first"
    assert not (dist / "models").exists(), "dist/ has a local test model in it: rebuild without VITE_LOCAL_MODEL"

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(dist, tmp, dirs_exist_ok=True)
        Path(tmp, "README.md").write_text(FRONT_MATTER)
        api.upload_folder(folder_path=tmp, repo_id=space, repo_type="space", delete_patterns=["assets/*"])
    print(f"Deployed to https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
