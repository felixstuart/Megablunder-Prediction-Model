# Megablunder Classifier

![Typing a sentence into the Megablunder Classifier, which labels it CASE](docs/demo.gif)

Try it live: [DeBERTa-xsmall (more accurate)](https://felixstuart.github.io/Megablunder-Prediction-Model/) · [ELECTRA-small (faster to load)](https://felixstuart.github.io/Megablunder-Prediction-Model/electra/)

## Description

My high school teaches a set of eight grammatical errors known as Megablunders: pronoun reference (PR), sentence fragments (FRAG), pronoun case (CASE), dangling modifiers (DM), misplaced modifiers (MM), agreement (AGREE: subject–verb and pronoun–antecedent), run-on sentences (ROS), and parallelism (PAR). The classifier names the Megablunder in a sentence, or says it has none (NONE).

This repository contains:
- The training code (in /model): an ensemble of three fine-tuned DeBERTa-v3-large models, distilled into small models that run in the browser
- A Vite app (in /website) that runs the small model in your browser
- A Gradio app (in /space) for the full-size ensemble, and a FastAPI service (in /server)

The model was trained on 154 real sentences, about 3,800 generated sentences, and 560 converted questions from Isaac Wu's problem creator. After each training run, I looked at the sentences the model got wrong and added generated sentences targeting those weak areas.

## Results

| Model | Accuracy on real sentences |
|---|---|
| ELECTRA-small, first version | 74.7% |
| DeBERTa-v3-large ensemble | 94.2% (cross-validation), 25 of 26 on held-out sentences |
| DeBERTa-xsmall, distilled (website) | 89.1% |
| ELECTRA-small, distilled (website) | 82.0% |

Accuracy is 5-fold cross-validation on the real sentences, where a sentence and its rewrite are always in the same fold.

## Usage

### Website

    cd website
    npm install
    npm run dev

To use your own model, export it with `model/export_onnx.py` and see `website/README.md`.

### Model

Training needs a GPU, so I ran it on Kaggle: `model/kaggle_final.py` trains the ensemble and `model/kaggle_distil.py` distils it into the small models.

## Resources

- [Hugging Face Fine-Tuning Tutorial](https://huggingface.co/docs/transformers/en/training)
- [Isaac Wu's Megablunder Problem Creator](https://github.com/isaacwu2000/Megablunder-Problem-Creator)

I used Claude Code to help me refine the model during training and generate many training sentences.

## License

MIT License - see LICENSE file for details.
