"""DistilBERT fine-tuning utilities for four-way ticket classification."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from baselines import compute_metrics
from prepare import ID2LABEL, LABEL2ID

MODEL_NAME = "distilbert/distilbert-base-uncased"


class TicketDataset(Dataset):
    """Tokenized text classification dataset for PyTorch DataLoader."""

    def __init__(
        self,
        encodings: dict[str, list[list[int]]],
        labels: list[int] | None = None,
    ) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def get_device() -> torch.device:
    """Select the available torch device (CPU or GPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def tokenize_texts(
    tokenizer: Any,
    texts: list[str],
    max_length: int = 96,
) -> dict[str, list[list[int]]]:
    """Tokenize texts with truncation up to max_length (padding handled per batch)."""
    encoded = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_length,
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }


def freeze_body(model: Any) -> int:
    """Freeze DistilBERT body parameters and return count of trainable parameters."""
    for param in model.distilbert.parameters():
        param.requires_grad = False
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def body_state_snapshot(model: Any) -> dict[str, torch.Tensor]:
    """Clone body parameter tensors on CPU to verify whether body weights change."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.distilbert.named_parameters()
    }


def body_weights_unchanged(
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> bool:
    """Return True iff every body parameter tensor is identical to before."""
    for name, before_tensor in before.items():
        if name not in after:
            return False
        if not torch.equal(before_tensor, after[name].detach().cpu()):
            return False
    return True


def build_model(model_name: str = MODEL_NAME, mode: str = "full") -> Any:
    """Load DistilBERT sequence classifier with label mappings configured."""
    if mode not in {"head_only", "full"}:
        raise ValueError(f"Unsupported mode '{mode}'. Use 'head_only' or 'full'.")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        attn_implementation="eager",
    )
    if mode == "head_only":
        freeze_body(model)
    return model


@torch.no_grad()
def predict_texts(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device | None = None,
    batch_size: int = 32,
    max_length: int = 96,
) -> list[str]:
    """Predict string label names for a list of texts."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    encodings = tokenize_texts(tokenizer, texts, max_length=max_length)
    dataset = TicketDataset(encodings)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    preds: list[str] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
        preds.extend(ID2LABEL[int(idx)] for idx in pred_ids)
    return preds


@dataclass
class TrainResult:
    model: Any
    tokenizer: Any
    history: list[dict[str, float]]


def train_distilbert(
    train_texts: list[str],
    train_labels: list[str],
    val_texts: list[str],
    val_labels: list[str],
    mode: str = "full",
    lr: float = 5e-5,
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 96,
    weight_decay: float = 0.01,
    seed: int = 42,
    model_name: str = MODEL_NAME,
) -> TrainResult:
    """Fine-tune DistilBERT (head_only or full) and log train loss + val metrics per epoch."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator()
    generator.manual_seed(int(rng.integers(0, 2**31 - 1)))

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = build_model(model_name=model_name, mode=mode).to(device)

    train_y = [LABEL2ID[lbl] for lbl in train_labels]
    train_enc = tokenize_texts(tokenizer, train_texts, max_length=max_length)
    train_ds = TicketDataset(train_enc, labels=train_y)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += float(loss.item())
            steps += 1

        avg_train_loss = running_loss / max(1, steps)
        val_preds = predict_texts(
            model=model,
            tokenizer=tokenizer,
            texts=val_texts,
            device=device,
            batch_size=32,
            max_length=max_length,
        )
        val_scores = compute_metrics(val_labels, val_preds)

        row = {
            "epoch": float(epoch),
            "train_loss": avg_train_loss,
            "val_accuracy": val_scores["accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
        }
        history.append(row)

    return TrainResult(model=model, tokenizer=tokenizer, history=history)


def save_model_artifacts(model: Any, tokenizer: Any, output_dir: str = "model") -> None:
    """Save fine-tuned model weights/config and tokenizer files."""
    model_to_save = copy.deepcopy(model).cpu()
    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
