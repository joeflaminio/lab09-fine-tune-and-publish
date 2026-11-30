"""Baseline models for Lab 09: most common label and TF-IDF + LogisticRegression."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline, make_pipeline


def compute_metrics(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
) -> dict[str, float]:
    """Return accuracy and macro F1 scores."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def fit_most_common(train_labels: list[str] | np.ndarray) -> str:
    """Return the most common label in train_labels."""
    labels_list = list(train_labels)
    if not labels_list:
        raise ValueError("train_labels must not be empty.")
    counts = Counter(labels_list)
    # Tie-break deterministically by first occurrence order
    best_label = max(counts.keys(), key=lambda lbl: (counts[lbl], -labels_list.index(lbl)))
    return best_label


def predict_most_common(majority_label: str, n_rows: int) -> list[str]:
    """Predict majority_label for n_rows examples."""
    return [majority_label] * n_rows


def fit_tfidf_logreg(
    train_texts: list[str] | np.ndarray,
    train_labels: list[str] | np.ndarray,
    seed: int = 42,
) -> Pipeline:
    """Fit a TF-IDF + LogisticRegression baseline on training data only."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(C=10.0, max_iter=1000, random_state=seed),
    )
    model.fit(list(train_texts), list(train_labels))
    return model


def predict_tfidf_logreg(model: Pipeline, texts: list[str] | np.ndarray) -> list[str]:
    """Predict labels for texts using a fitted TF-IDF + LogisticRegression model."""
    preds: Any = model.predict(list(texts))
    return [str(p) for p in preds]
