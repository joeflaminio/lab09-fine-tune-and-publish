"""Gradio web app for classifying rider support messages into four queues."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from prepare import ID2LABEL, LABEL2ID

LOCAL_MODEL_DIR = Path("model")
FALLBACK_MODEL_NAME = "distilbert/distilbert-base-uncased"


def load_classifier(model_dir: Path = LOCAL_MODEL_DIR):
    """Load fine-tuned model and tokenizer from local model/ directory if available."""
    source = str(model_dir) if model_dir.exists() else FALLBACK_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.eval()
    return model, tokenizer


MODEL, TOKENIZER = load_classifier()


@torch.no_grad()
def classify_ticket(message: str) -> tuple[str, dict[str, float]]:
    """Return predicted queue label and probability dictionary for a message."""
    cleaned = (message or "").strip()
    if not cleaned:
        return "unknown", {label: 0.0 for label in LABEL2ID}

    encoded = TOKENIZER(
        cleaned,
        truncation=True,
        max_length=96,
        return_tensors="pt",
    )
    logits = MODEL(**encoded).logits[0]
    probs = torch.softmax(logits, dim=-1).cpu().tolist()

    id2label = MODEL.config.id2label
    scores: dict[str, float] = {}
    for idx, prob in enumerate(probs):
        label_name = id2label.get(idx, id2label.get(str(idx), ID2LABEL[idx]))
        scores[str(label_name)] = float(prob)

    best_label = max(scores.items(), key=lambda kv: kv[1])[0]
    return best_label, scores


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks interface."""
    examples = [
        ["I was charged twice for my ride this morning and need a refund."],
        ["The front brake is squeaking badly and the chain keeps slipping off."],
        ["The dock at Spadina and College has zero bikes available and the screen is blank."],
        ["I changed my email address and can't log into my account anymore."],
    ]

    with gr.Blocks(title="Support Ticket Queue Classifier") as demo:
        gr.Markdown("# Rider Support Ticket Queue Classifier")
        gr.Markdown(
            "Enter a rider support message to route it to **billing**, **bike_fault**, "
            "**station**, or **account**."
        )

        with gr.Row():
            with gr.Column():
                inp = gr.Textbox(
                    label="Support Message",
                    placeholder="Type or paste a rider message here...",
                    lines=4,
                )
                submit_btn = gr.Button("Classify Message", variant="primary")
            with gr.Column():
                pred_label = gr.Textbox(label="Predicted Queue", interactive=False)
                pred_probs = gr.Label(label="Queue Probabilities", num_top_classes=4)

        gr.Examples(examples=examples, inputs=inp)

        submit_btn.click(fn=classify_ticket, inputs=inp, outputs=[pred_label, pred_probs])
        inp.submit(fn=classify_ticket, inputs=inp, outputs=[pred_label, pred_probs])

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", share=False)
