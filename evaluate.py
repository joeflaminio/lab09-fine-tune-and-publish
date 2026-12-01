"""Final validation-based selection and single-pass scoring on test and own messages."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from baselines import compute_metrics, fit_tfidf_logreg, predict_tfidf_logreg
from finetune import predict_texts, save_model_artifacts, train_distilbert
from prepare import load_own_messages, make_split, small_sample


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score test split and own 40 messages once using final choice."
    )
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--model-dir", type=str, default="model")
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = make_split(seed=2026)
    sample_df = small_sample(train_df, n=args.train_size, seed=args.seed)

    s_texts = sample_df["text"].tolist()
    s_labels = sample_df["label"].tolist()
    val_texts = val_df["text"].tolist()
    val_labels = val_df["label"].tolist()
    test_texts = test_df["text"].tolist()
    test_labels = test_df["label"].tolist()

    # Final model chosen on validation at largest sample size: distilbert_full
    print(
        f"Training final chosen model (distilbert_full) on n={args.train_size}, "
        f"seed={args.seed}, lr={args.lr}, epochs={args.epochs}..."
    )
    ft_result = train_distilbert(
        train_texts=s_texts,
        train_labels=s_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        mode="full",
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        seed=args.seed,
    )
    val_metrics = compute_metrics(
        val_labels,
        predict_texts(
            ft_result.model,
            ft_result.tokenizer,
            val_texts,
            batch_size=32,
            max_length=args.max_length,
        ),
    )

    # Fit TF-IDF + LogReg on the same sample for side-by-side baseline comparison
    tfidf_model = fit_tfidf_logreg(s_texts, s_labels, seed=args.seed)

    # Single-pass scoring on the held-out test set
    test_preds_ft = predict_texts(
        ft_result.model,
        ft_result.tokenizer,
        test_texts,
        batch_size=32,
        max_length=args.max_length,
    )
    test_metrics_ft = compute_metrics(test_labels, test_preds_ft)

    test_preds_tfidf = predict_tfidf_logreg(tfidf_model, test_texts)
    test_metrics_tfidf = compute_metrics(test_labels, test_preds_tfidf)

    test_summary_df = pd.DataFrame(
        [
            {
                "split": "test",
                "sample_size": args.train_size,
                "seed": args.seed,
                "method": "distilbert_full",
                "selected_from_val": True,
                "accuracy": test_metrics_ft["accuracy"],
                "macro_f1": test_metrics_ft["macro_f1"],
            },
            {
                "split": "test",
                "sample_size": args.train_size,
                "seed": args.seed,
                "method": "tfidf_logreg",
                "selected_from_val": False,
                "accuracy": test_metrics_tfidf["accuracy"],
                "macro_f1": test_metrics_tfidf["macro_f1"],
            },
        ]
    )
    test_summary_df.to_csv(reports_dir / "test_results.csv", index=False)

    # Single-pass scoring on your 40 custom messages
    own_df = load_own_messages("data/own_messages.csv")
    own_texts = own_df["text"].tolist()
    own_labels = own_df["label"].tolist()

    own_preds_ft = predict_texts(
        ft_result.model,
        ft_result.tokenizer,
        own_texts,
        batch_size=32,
        max_length=args.max_length,
    )
    own_metrics_ft = compute_metrics(own_labels, own_preds_ft)

    own_preds_tfidf = predict_tfidf_logreg(tfidf_model, own_texts)
    own_metrics_tfidf = compute_metrics(own_labels, own_preds_tfidf)

    own_detail_df = own_df.copy()
    own_detail_df["pred_distilbert_full"] = own_preds_ft
    own_detail_df["correct_distilbert_full"] = (
        own_detail_df["label"] == own_detail_df["pred_distilbert_full"]
    )
    own_detail_df["pred_tfidf_logreg"] = own_preds_tfidf
    own_detail_df["correct_tfidf_logreg"] = (
        own_detail_df["label"] == own_detail_df["pred_tfidf_logreg"]
    )
    own_detail_df.to_csv(reports_dir / "own_messages_predictions.csv", index=False)

    own_summary_df = pd.DataFrame(
        [
            {
                "dataset": "own_messages_40",
                "sample_size": args.train_size,
                "seed": args.seed,
                "method": "distilbert_full",
                "selected_from_val": True,
                "accuracy": own_metrics_ft["accuracy"],
                "macro_f1": own_metrics_ft["macro_f1"],
            },
            {
                "dataset": "own_messages_40",
                "sample_size": args.train_size,
                "seed": args.seed,
                "method": "tfidf_logreg",
                "selected_from_val": False,
                "accuracy": own_metrics_tfidf["accuracy"],
                "macro_f1": own_metrics_tfidf["macro_f1"],
            },
        ]
    )
    own_summary_df.to_csv(reports_dir / "own_messages_results.csv", index=False)

    # Save chosen model artifacts locally so Step 8 can reuse/verify them
    save_model_artifacts(ft_result.model, ft_result.tokenizer, output_dir=args.model_dir)

    print("\n=== Step 7 Single-Pass Evaluation Summary ===")
    print(
        f"Chosen model (distilbert_full) Val  -> "
        f"acc={val_metrics['accuracy']:.4f}, macro_f1={val_metrics['macro_f1']:.4f}"
    )
    print(
        f"Chosen model (distilbert_full) Test -> "
        f"acc={test_metrics_ft['accuracy']:.4f}, macro_f1={test_metrics_ft['macro_f1']:.4f}"
    )
    print(
        f"Baseline     (tfidf_logreg)    Test -> "
        f"acc={test_metrics_tfidf['accuracy']:.4f}, macro_f1={test_metrics_tfidf['macro_f1']:.4f}"
    )
    print(
        f"Chosen model (distilbert_full) Own40 -> "
        f"acc={own_metrics_ft['accuracy']:.4f}, macro_f1={own_metrics_ft['macro_f1']:.4f}"
    )
    print(
        f"Baseline     (tfidf_logreg)    Own40 -> "
        f"acc={own_metrics_tfidf['accuracy']:.4f}, macro_f1={own_metrics_tfidf['macro_f1']:.4f}"
    )
    print("\nSaved:")
    print(f"  - {reports_dir / 'test_results.csv'}")
    print(f"  - {reports_dir / 'own_messages_results.csv'}")
    print(f"  - {reports_dir / 'own_messages_predictions.csv'}")
    print(f"  - {args.model_dir}/ (ignored by git via .gitignore)")


if __name__ == "__main__":
    main()


def save_test_confusion_matrix(y_true: list[str], y_pred: list[str], reports_dir: Path) -> None:
    """Save test confusion matrix as both CSV and PNG."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    labels = ["billing", "bike_fault", "station", "account"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    cm_df.to_csv(reports_dir / "test_confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Test Set Confusion Matrix (distilbert_full)")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
