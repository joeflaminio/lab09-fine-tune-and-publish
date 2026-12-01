"""Unit tests for Lab 09 data splits, baselines, app inference, and artifacts."""

from pathlib import Path
import pytest

from app import classify_ticket
from baselines import (
    compute_metrics,
    fit_most_common,
    fit_tfidf_logreg,
    predict_most_common,
    predict_tfidf_logreg,
)
from prepare import LABEL2ID, load_own_messages, make_split, small_sample


def test_split_sizes_and_disjoint():
    train_df, val_df, test_df = make_split(seed=2026)
    assert len(train_df) == 720
    assert len(val_df) == 240
    assert len(test_df) == 240
    assert len(train_df) + len(val_df) + len(test_df) == 1200
    assert set(train_df["label"]) == set(LABEL2ID.keys())
    assert set(val_df["label"]) == set(LABEL2ID.keys())
    assert set(test_df["label"]) == set(LABEL2ID.keys())


def test_split_is_deterministic():
    t1, v1, te1 = make_split(seed=2026)
    t2, v2, te2 = make_split(seed=2026)
    assert t1["text"].tolist() == t2["text"].tolist()
    assert v1["label"].tolist() == v2["label"].tolist()
    assert te1["text"].tolist() == te2["text"].tolist()


@pytest.mark.parametrize("n_rows", [50, 150, 300])
def test_small_sample_size_and_labels(n_rows):
    train_df, _, _ = make_split(seed=2026)
    sampled = small_sample(train_df, n=n_rows, seed=42)
    assert len(sampled) == n_rows
    assert set(sampled["label"]).issubset(set(LABEL2ID.keys()))


def test_most_common_baseline():
    labels = ["billing", "billing", "station", "account"]
    majority = fit_most_common(labels)
    assert majority == "billing"
    preds = predict_most_common(majority, 3)
    assert preds == ["billing", "billing", "billing"]


def test_tfidf_logreg_baseline_and_metrics():
    train_df, val_df, _ = make_split(seed=2026)
    sample = small_sample(train_df, n=120, seed=42)
    model = fit_tfidf_logreg(sample["text"].tolist(), sample["label"].tolist(), seed=42)
    preds = predict_tfidf_logreg(model, val_df["text"].tolist())
    metrics = compute_metrics(val_df["label"].tolist(), preds)
    assert len(preds) == len(val_df)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_own_messages_file():
    own_df = load_own_messages("data/own_messages.csv")
    assert len(own_df) == 40
    assert {"text", "label"}.issubset(set(own_df.columns))


def test_app_classify_ticket_returns_all_queues():
    label, probs = classify_ticket("I was billed twice on my last ride.")
    assert label in LABEL2ID
    assert set(probs.keys()) == set(LABEL2ID.keys())
    assert abs(sum(probs.values()) - 1.0) < 1e-4


def test_required_docs_and_reports_exist():
    for rel_path in [
        "MODEL_CARD.md",
        "REPORT.md",
        "README.md",
        "reports/results.csv",
        "reports/learning_curve.png",
        "reports/confusion_matrix.png",
    ]:
        assert Path(rel_path).exists(), f"Missing required file: {rel_path}"
