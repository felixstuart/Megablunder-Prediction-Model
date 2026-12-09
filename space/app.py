"""The full-size Megablunder classifier as a Gradio app (a Hugging Face Space).

Three DeBERTa-v3-large models, trained with different seeds by
model/final_ensemble.py, each give their probabilities and the app averages
them. The models are read from models/seed*/ next to this file.
"""
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).parent
DIRS = sorted((HERE / "models").glob("seed*"))
torch.set_num_threads(max(1, torch.get_num_threads()))
tokenizer = AutoTokenizer.from_pretrained(DIRS[0])
models = [AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32).eval() for d in DIRS]
LABELS = [models[0].config.id2label[i] for i in range(models[0].config.num_labels)]

NAMES = {
    "AGREE": "Agreement error (subject and verb, or pronoun and antecedent)",
    "DM": "Dangling modifier",
    "MM": "Misplaced or squinting modifier",
    "ROS": "Run-on sentence or comma splice",
    "PR": "Faulty pronoun reference",
    "PAR": "Faulty parallelism or illogical comparison",
    "FRAG": "Sentence fragment",
    "CASE": "Pronoun case error",
    "NONE": "No Megablunder: the sentence is correct",
}


@torch.no_grad()
def classify(text):
    text = (text or "").strip()
    if not text:
        return {}, ""
    enc = tokenizer(text, truncation=True, max_length=192, return_tensors="pt")
    probs = sum(torch.softmax(m(**enc).logits[0], -1) for m in models) / len(models)
    best = LABELS[int(probs.argmax())]
    return {NAMES[l]: float(p) for l, p in zip(LABELS, probs)}, f"**{best}**: {NAMES[best]}"


EXAMPLES = [
    "Walking to the station in the rain, my umbrella blew inside out.",
    "Each of the volunteers have signed up for a shift on Saturday.",
    "The coach gave the trophies to Maria and I after the final game.",
    "The museum closes at five, visitors must leave through the side door.",
    "Neither the players nor the coach was happy with the new schedule.",
    "She likes hiking, swimming, and to ride her bike along the coast.",
]

with gr.Blocks(title="Megablunder Classifier") as demo:
    gr.Markdown("# Megablunder Classifier\nType a sentence and the model names its Megablunder, or says it has none.")
    box = gr.Textbox(label="Sentence", lines=3, placeholder="Type or paste one sentence")
    btn = gr.Button("Check", variant="primary")
    verdict = gr.Markdown()
    probs = gr.Label(label="How sure it is", num_top_classes=4)
    gr.Examples(EXAMPLES, inputs=box)
    gr.Markdown("Three DeBERTa-v3-large models averaged. On real sentences it never saw it gets about 19 in 20 "
                "right; it can still be wrong, especially on sentences that could be read two ways.")
    btn.click(classify, box, [probs, verdict])
    box.submit(classify, box, [probs, verdict])

if __name__ == "__main__":
    demo.launch()
