"""Dataset loading and preparation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_LONG_FORMAT_COLUMNS = [
    "dair_ai_id",
    "original_text",
    "original_emotion",
    "emotion_type",
    "style",
    "rewritten_text",
]


def load_long_dataset(path: str | Path) -> pd.DataFrame:
    """Load the project long-format dataset from CSV or Excel."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(dataset_path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(dataset_path)
    else:
        raise ValueError("Dataset must be a .csv, .xlsx, or .xls file")

    missing = [col for col in REQUIRED_LONG_FORMAT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    for col in REQUIRED_LONG_FORMAT_COLUMNS:
        df[col] = df[col].astype(str).fillna("").str.strip()

    df = df[df["original_text"].ne("") & df["rewritten_text"].ne("")]
    return df.reset_index(drop=True)


def build_sentiment_dataframe(
    df: pd.DataFrame,
    *,
    label_column: str = "original_emotion",
    text_column: str = "original_text",
    id_column: str = "dair_ai_id",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Build one-row-per-source-text data for BERT emotion classification."""

    for col in [label_column, text_column, id_column]:
        if col not in df.columns:
            raise ValueError(f"Column not found in dataset: {col}")

    work = df[[id_column, text_column, label_column]].copy()
    work = work.rename(columns={id_column: "id", text_column: "text", label_column: "label"})
    work["text"] = work["text"].astype(str).fillna("").str.strip()
    work["label"] = work["label"].astype(str).fillna("").str.strip()
    work = work[work["text"].ne("") & work["label"].ne("")]
    work = work.drop_duplicates(subset="id", keep="first").reset_index(drop=True)

    labels = sorted(work["label"].unique())
    label2id = {label: idx for idx, label in enumerate(labels)}
    work["label_id"] = work["label"].map(label2id).astype(int)

    return work, label2id


def build_generator_dataframe(
    df: pd.DataFrame,
    *,
    emotion_column: str = "emotion_type",
    style_column: str = "style",
    source_column: str = "original_text",
    target_column: str = "rewritten_text",
) -> pd.DataFrame:
    """Build prompt/target pairs for T5 style rewriting.

    The enhanced version defaults to the fine-grained ``emotion_type`` column.
    This avoids many identical prompts with different target rewrites.
    """

    for col in [emotion_column, style_column, source_column, target_column]:
        if col not in df.columns:
            raise ValueError(f"Column not found in dataset: {col}")

    work = df[[emotion_column, style_column, source_column, target_column]].copy()
    work = work.rename(
        columns={
            emotion_column: "emotion",
            style_column: "style",
            source_column: "source_text",
            target_column: "target_text",
        }
    )
    for col in ["emotion", "style", "source_text", "target_text"]:
        work[col] = work[col].astype(str).fillna("").str.strip()
    work = work[
        work["emotion"].ne("")
        & work["style"].ne("")
        & work["source_text"].ne("")
        & work["target_text"].ne("")
    ]
    work["input_text"] = work.apply(
        lambda row: format_rewrite_prompt(row["source_text"], row["emotion"], row["style"]),
        axis=1,
    )
    work = work.drop_duplicates(subset=["input_text", "target_text"], keep="first")
    return work[["input_text", "target_text", "emotion", "style", "source_text"]].reset_index(
        drop=True
    )


def format_rewrite_prompt(text: str, emotion: str, style: str) -> str:
    """Return the prompt format used consistently by training, CLI, and GUI."""

    return f"emotion: {emotion}, rewrite as {style}: {text}"


def dataset_summary(df: pd.DataFrame, columns: Iterable[str] | None = None) -> dict[str, object]:
    """Return a small JSON-serializable summary for README/debugging output."""

    summary_columns = list(columns or ["original_emotion", "emotion_type", "style"])
    summary: dict[str, object] = {"rows": int(len(df)), "columns": list(df.columns)}
    for col in summary_columns:
        if col in df.columns:
            summary[col] = df[col].value_counts(dropna=False).to_dict()
    if "dair_ai_id" in df.columns:
        summary["unique_dair_ai_id"] = int(df["dair_ai_id"].nunique())
    return summary
