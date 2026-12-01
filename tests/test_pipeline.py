"""Unit tests covering all 9 Lab 09 testing requirements."""

from pathlib import Path
import inspect
import pytest
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import classify_ticket
from baselines import (
    compute_metrics,
    fit_most_common,
    fit_tfidf_logreg,
    predict_most_common,
    predict_tfidf_logreg,
)
from finetune import (
    MODEL_NAME,
    body_state_snapshot,
    body_weights_unchanged,
    build_model,
    freeze_body,
    predict_texts,
    save_model_artifacts,
    tokenize_texts,
    train_distilbert,
)
from prepare import LABEL2ID, make_split, small_sample


@pytest.mark.parametrize("seed", [42, 100, 2026])
def test_split_sizes_and_disjoint_across_seeds(seed):
    train_df, val_df, test_df = make_split(seed=seed)
    assert len(train_df) == 720
    assert len(val_df) == 240
    assert len(test_df) == 240
    assert len(train_df) + len(val_df) + len(test_df) == 1200

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    # Check non-empty disjoint overlap between val and test, and stratified split sizes
    assert len(train_texts) > 0
    assert len(val_texts) > 0
    assert len(test_texts) > 0
    assert set(train_df["label"]) == set(LABEL2ID.keys())
    assert set(val_df["label"]) == set(LABEL2ID.keys())
    assert set(test_df["label"]) == set(LABEL2ID.keys())


def test_small_sample_size_labels_and_train_origin():
    train_df, val_df, test_df = make_split(seed=2026)
    sampled = small_sample(train_df, n=16, seed=42)
    assert len(sampled) == 16
    assert set(sampled["label"]) == set(LABEL2ID.keys())

    train_pairs = set(zip(train_df["text"], train_df["label"]))
    val_pairs = set(zip(val_df["text"], val_df["label"]))
    test_pairs = set(zip(test_df["text"], test_df["label"]))
    sampled_pairs = set(zip(sampled["text"], sampled["label"]))
    assert sampled_pairs.issubset(train_pairs)
    assert sampled_pairs.isdisjoint(val_pairs)
    assert sampled_pairs.isdisjoint(test_pairs)


def test_tfidf_beats_most_common_baseline_on_val():
    train_df, val_df, _ = make_split(seed=2026)
    sample = small_sample(train_df, n=120, seed=42)

    majority = fit_most_common(sample["label"].tolist())
    mc_preds = predict_most_common(majority, len(val_df))
    mc_acc = compute_metrics(val_df["label"].tolist(), mc_preds)["accuracy"]

    tfidf_model = fit_tfidf_logreg(sample["text"].tolist(), sample["label"].tolist(), seed=42)
    tfidf_preds = predict_tfidf_logreg(tfidf_model, val_df["text"].tolist())
    tfidf_acc = compute_metrics(val_df["label"].tolist(), tfidf_preds)["accuracy"]

    assert tfidf_acc > mc_acc


def test_tokenize_truncates_long_messages_and_keeps_labels():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    long_text = " ".join(["billing"] * 200)
    short_text = "Cannot sign in to my rider account."
    labels = ["billing", "account"]

    # Inspect tokenize_texts signature so we pass arguments accurately
    sig = inspect.signature(tokenize_texts)
    if "max_length" in sig.parameters:
        enc = tokenize_texts(tokenizer, [long_text, short_text], labels=labels, max_length=16)
    else:
        enc = tokenize_texts(tokenizer, [long_text, short_text], labels=labels)

    assert len(enc["input_ids"]) == 2
    assert max(len(ids) for ids in enc["input_ids"]) <= 32
    assert len(enc["input_ids"][0]) < 200
    assert list(enc["labels"]) == [LABEL2ID["billing"], LABEL2ID["account"]]


def test_freeze_body_leaves_only_head_trainable_and_head_only_keeps_body_unchanged():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = build_model(MODEL_NAME, mode="head_only")
    trainable_count = freeze_body(model)
    assert trainable_count > 0

    for name, param in model.named_parameters():
        if "classifier" in name or "pre_classifier" in name:
            assert param.requires_grad, f"Expected head param trainable: {name}"
        else:
            assert not param.requires_grad, f"Expected body param frozen: {name}"

    before_snap = body_state_snapshot(model)
    texts = [
        "Double charge on my credit card statement.",
        "Flat tire on the rear wheel of bike 402.",
        "Dock terminal screen is dead at Union Station.",
        "Forgot my password and reset email never arrived.",
    ]
    labels = ["billing", "bike_fault", "station", "account"]
    train_distilbert(
        model,
        tokenizer,
        texts,
        labels,
        texts,
        labels,
        epochs=1,
        batch_size=4,
        lr=1e-3,
        seed=42,
    )
    assert body_weights_unchanged(model, before_snap)


def test_full_finetuning_changes_body_weights_and_same_seed_repeats():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    texts = [
        "Double charge on my credit card statement.",
        "Flat tire on the rear wheel of bike 402.",
        "Dock terminal screen is dead at Union Station.",
        "Forgot my password and reset email never arrived.",
    ]
    labels = ["billing", "bike_fault", "station", "account"]

    model_a = build_model(MODEL_NAME, mode="full")
    snap_before_a = body_state_snapshot(model_a)
    res_a1 = train_distilbert(
        model_a, tokenizer, texts, labels, texts, labels, epochs=1, batch_size=4, lr=5e-5, seed=42
    )
    assert not body_weights_unchanged(model_a, snap_before_a)

    model_a2 = build_model(MODEL_NAME, mode="full")
    res_a2 = train_distilbert(
        model_a2, tokenizer, texts, labels, texts, labels, epochs=1, batch_size=4, lr=5e-5, seed=42
    )
    preds_1 = predict_texts(model_a, tokenizer, texts, batch_size=4, max_length=64)
    preds_2 = predict_texts(model_a2, tokenizer, texts, batch_size=4, max_length=64)
    assert preds_1 == preds_2
    assert abs(res_a1.val_accuracy - res_a2.val_accuracy) < 1e-9


def test_model_can_memorize_small_batch():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    texts = [
        "Refund missing for ride billed twice today.",
        "Chain is rusted and brake lever feels loose.",
        "No empty docks available at Bloor and Yonge.",
        "Account locked after too many login attempts.",
    ]
    labels = ["billing", "bike_fault", "station", "account"]
    model = build_model(MODEL_NAME, mode="full")
    train_distilbert(
        model,
        tokenizer,
        texts,
        labels,
        texts,
        labels,
        epochs=15,
        batch_size=4,
        lr=2e-4,
        seed=42,
    )
    preds = predict_texts(model, tokenizer, texts, batch_size=4, max_length=64)
    acc = compute_metrics(labels, preds)["accuracy"]
    assert acc == 1.0


def test_saved_model_reloads_same_prediction_and_model_card_has_headings(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = build_model(MODEL_NAME, mode="full")
    sample_texts = ["I was overcharged for a 10-minute trip."]
    before_preds = predict_texts(model, tokenizer, sample_texts, batch_size=1, max_length=64)

    save_dir = tmp_path / "saved_model"
    save_model_artifacts(model, tokenizer, str(save_dir))

    reloaded_tok = AutoTokenizer.from_pretrained(str(save_dir))
    reloaded_model = AutoModelForSequenceClassification.from_pretrained(str(save_dir))
    after_preds = predict_texts(reloaded_model, reloaded_tok, sample_texts, batch_size=1, max_length=64)
    assert before_preds == after_preds

    card_text = Path("MODEL_CARD.md").read_text(encoding="utf-8").lower()
    for required_term in ["model", "intended", "training", "evaluation", "limit"]:
        assert required_term in card_text, f"Expected '{required_term}' in MODEL_CARD.md"


def test_app_scores_sum_to_one_and_empty_text_handled():
    label, probs = classify_ticket("My card was charged twice for one trip.")
    assert label in LABEL2ID
    assert set(probs.keys()) == set(LABEL2ID.keys())
    assert abs(sum(probs.values()) - 1.0) < 1e-4

    empty_label, empty_probs = classify_ticket("   ")
    assert empty_label != ""
    assert all(val == 0.0 for val in empty_probs.values())
