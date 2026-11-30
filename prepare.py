"""Data split and stratified small-sample utilities for Lab 09."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import LABELS, make_tickets

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}


def make_split(
    seed: int = 2026,
    data_seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a non-overlapping 60/20/20 stratified train/val/test split."""
    df = make_tickets(seed=data_seed).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.40,
        random_state=seed,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def small_sample(
    train_df: pd.DataFrame,
    n: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw a stratified sample of n rows from train_df."""
    if n <= 0 or n > len(train_df):
        raise ValueError(f"Sample size n={n} must be between 1 and {len(train_df)}.")
    if n == len(train_df):
        return train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    sampled_df, _ = train_test_split(
        train_df,
        train_size=n,
        random_state=seed,
        stratify=train_df["label"],
    )
    return sampled_df.reset_index(drop=True)


def load_own_messages(path: str = "data/own_messages.csv") -> pd.DataFrame:
    """Load the 40 custom messages."""
    return pd.read_csv(path).reset_index(drop=True)
