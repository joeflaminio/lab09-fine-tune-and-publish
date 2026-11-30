"""Run the multi-size, multi-seed baseline and DistilBERT experiment grid."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baselines import (
    compute_metrics,
    fit_most_common,
    fit_tfidf_logreg,
    predict_most_common,
    predict_tfidf_logreg,
)
from finetune import train_distilbert
from prepare import make_split, small_sample


def run_grid(
    sizes: list[int] | None = None,
    seeds: list[int] | None = None,
    epochs: int = 3,
    head_only_lr: float = 1e-3,
    full_lr: float = 5e-5,
    batch_size: int = 16,
    max_length: int = 96,
    output_dir: str = "reports",
) -> pd.DataFrame:
    """Run baselines and head-only/full DistilBERT across sample sizes and seeds."""
    if sizes is None:
        sizes = [50, 150, 300]
    if seeds is None:
        seeds = [42, 100, 202]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df, val_df, _ = make_split(seed=2026)
    val_texts = val_df["text"].tolist()
    val_labels = val_df["label"].tolist()

    records: list[dict[str, Any]] = []
    total_ft_runs = len(sizes) * len(seeds) * 2
    ft_counter = 0

    for n in sizes:
        for seed in seeds:
            sample_df = small_sample(train_df, n=n, seed=seed)
            s_texts = sample_df["text"].tolist()
            s_labels = sample_df["label"].tolist()

            # 1. Most common baseline
            t0 = time.perf_counter()
            maj_label = fit_most_common(s_labels)
            maj_preds = predict_most_common(maj_label, len(val_texts))
            maj_metrics = compute_metrics(val_labels, maj_preds)
            records.append(
                {
                    "sample_size": n,
                    "seed": seed,
                    "method": "most_common",
                    "lr": np.nan,
                    "epochs": 0,
                    "val_accuracy": maj_metrics["accuracy"],
                    "val_macro_f1": maj_metrics["macro_f1"],
                    "final_train_loss": np.nan,
                    "elapsed_sec": time.perf_counter() - t0,
                }
            )

            # 2. TF-IDF + Logistic Regression baseline
            t0 = time.perf_counter()
            tfidf_model = fit_tfidf_logreg(s_texts, s_labels, seed=seed)
            tfidf_preds = predict_tfidf_logreg(tfidf_model, val_texts)
            tfidf_metrics = compute_metrics(val_labels, tfidf_preds)
            records.append(
                {
                    "sample_size": n,
                    "seed": seed,
                    "method": "tfidf_logreg",
                    "lr": np.nan,
                    "epochs": 0,
                    "val_accuracy": tfidf_metrics["accuracy"],
                    "val_macro_f1": tfidf_metrics["macro_f1"],
                    "final_train_loss": np.nan,
                    "elapsed_sec": time.perf_counter() - t0,
                }
            )

            # 3. DistilBERT variants (head_only and full)
            for mode, lr in [("head_only", head_only_lr), ("full", full_lr)]:
                ft_counter += 1
                print(
                    f"[{ft_counter}/{total_ft_runs}] Running DistilBERT "
                    f"mode={mode} | n={n} | seed={seed} | lr={lr}"
                )
                t0 = time.perf_counter()
                res = train_distilbert(
                    train_texts=s_texts,
                    train_labels=s_labels,
                    val_texts=val_texts,
                    val_labels=val_labels,
                    mode=mode,
                    lr=lr,
                    epochs=epochs,
                    batch_size=batch_size,
                    max_length=max_length,
                    seed=seed,
                )
                elapsed = time.perf_counter() - t0
                final_metrics = res.history[-1]
                print(
                    f"    -> val_acc={final_metrics['val_accuracy']:.4f}, "
                    f"val_macro_f1={final_metrics['val_macro_f1']:.4f}, "
                    f"loss={final_metrics['train_loss']:.4f} ({elapsed:.1f}s)"
                )
                records.append(
                    {
                        "sample_size": n,
                        "seed": seed,
                        "method": f"distilbert_{mode}",
                        "lr": lr,
                        "epochs": epochs,
                        "val_accuracy": final_metrics["val_accuracy"],
                        "val_macro_f1": final_metrics["val_macro_f1"],
                        "final_train_loss": final_metrics["train_loss"],
                        "elapsed_sec": elapsed,
                    }
                )

    results_df = pd.DataFrame(records)
    csv_path = out_path / "results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")
    return results_df


def print_summary_table(results_df: pd.DataFrame) -> None:
    """Print mean and min-max range for accuracy and macro F1 by sample size and method."""
    method_order = [
        "most_common",
        "tfidf_logreg",
        "distilbert_head_only",
        "distilbert_full",
    ]
    summary = (
        results_df.groupby(["sample_size", "method"], as_index=False)
        .agg(
            acc_mean=("val_accuracy", "mean"),
            acc_min=("val_accuracy", "min"),
            acc_max=("val_accuracy", "max"),
            f1_mean=("val_macro_f1", "mean"),
            f1_min=("val_macro_f1", "min"),
            f1_max=("val_macro_f1", "max"),
        )
    )
    summary["method_rank"] = summary["method"].apply(
        lambda m: method_order.index(m) if m in method_order else 99
    )
    summary = summary.sort_values(["sample_size", "method_rank"]).drop(
        columns=["method_rank"]
    )

    print("\n=== Validation Summary (Mean [Min - Max]) ===")
    print(
        f"{'Size':>5} | {'Method':<22} | {'Val Accuracy':<21} | {'Val Macro F1':<21}"
    )
    print("-" * 77)
    for _, row in summary.iterrows():
        acc_str = f"{row['acc_mean']:.4f} [{row['acc_min']:.4f}-{row['acc_max']:.4f}]"
        f1_str = f"{row['f1_mean']:.4f} [{row['f1_min']:.4f}-{row['f1_max']:.4f}]"
        print(
            f"{int(row['sample_size']):>5} | {row['method']:<22} | "
            f"{acc_str:<21} | {f1_str:<21}"
        )


def plot_learning_curve(
    results_df: pd.DataFrame,
    output_path: str = "reports/learning_curve.png",
) -> None:
    """Plot validation accuracy and macro F1 learning curves with min-max bands."""
    method_order = [
        ("most_common", "Most Common", "o--"),
        ("tfidf_logreg", "TF-IDF + LogReg", "s-."),
        ("distilbert_head_only", "DistilBERT (Head-Only)", "^-"),
        ("distilbert_full", "DistilBERT (Full)", "D-"),
    ]
    sizes = sorted(results_df["sample_size"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    metrics_cfg = [
        ("val_accuracy", "Validation Accuracy", axes[0]),
        ("val_macro_f1", "Validation Macro F1", axes[1]),
    ]

    for col, ylabel, ax in metrics_cfg:
        for method, label, style in method_order:
            sub = results_df[results_df["method"] == method]
            if sub.empty:
                continue
            grp = (
                sub.groupby("sample_size")[col]
                .agg(["mean", "min", "max"])
                .reindex(sizes)
            )
            means = grp["mean"].to_numpy(dtype=float)
            mins = grp["min"].to_numpy(dtype=float)
            maxs = grp["max"].to_numpy(dtype=float)

            ax.plot(sizes, means, style, label=label, linewidth=2, markersize=6)
            ax.fill_between(sizes, mins, maxs, alpha=0.15)

        ax.set_title(ylabel)
        ax.set_xlabel("Training Sample Size (n)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sizes)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, linestyle=":", alpha=0.6)

    axes[0].legend(loc="lower right", frameon=True)
    fig.suptitle(
        "Validation Learning Curves Across Sample Sizes (Mean with Min-Max Band)",
        fontsize=12,
    )
    fig.tight_layout()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    print(f"Saved learning curve plot to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 09 experiment grid.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick 1-size, 1-seed, 1-epoch smoke check first.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--head-only-lr", type=float, default=1e-3)
    parser.add_argument("--full-lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=96)
    args = parser.parse_args()

    if args.smoke:
        df = run_grid(
            sizes=[50],
            seeds=[42],
            epochs=1,
            head_only_lr=args.head_only_lr,
            full_lr=args.full_lr,
            batch_size=args.batch_size,
            max_length=args.max_length,
            output_dir="reports_smoke",
        )
        print_summary_table(df)
        plot_learning_curve(df, "reports_smoke/learning_curve.png")
        return

    df = run_grid(
        sizes=[50, 150, 300],
        seeds=[42, 100, 202],
        epochs=args.epochs,
        head_only_lr=args.head_only_lr,
        full_lr=args.full_lr,
        batch_size=args.batch_size,
        max_length=args.max_length,
        output_dir="reports",
    )
    print_summary_table(df)
    plot_learning_curve(df, "reports/learning_curve.png")


if __name__ == "__main__":
    main()
