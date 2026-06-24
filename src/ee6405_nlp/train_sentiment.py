"""Train the BERT emotion classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from .data import build_sentiment_dataframe, load_long_dataset
from .models import SentimentClassifier, resolve_device


class TextClassificationDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer: BertTokenizerFast, max_length: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dataloaders(
    df: pd.DataFrame,
    tokenizer: BertTokenizerFast,
    *,
    max_length: int,
    batch_size: int,
    val_ratio: float,
    seed: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, tuple[list[str], list[int]]]:
    texts = df["text"].tolist()
    labels = df["label_id"].tolist()
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(texts, labels))

    train_texts = [texts[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    train_ds = TextClassificationDataset(train_texts, train_labels, tokenizer, max_length)
    val_ds = TextClassificationDataset(val_texts, val_labels, tokenizer, max_length)
    pin_memory = torch.cuda.is_available()
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory),
        (val_texts, val_labels),
    )


def build_loss(labels: list[int], num_labels: int, class_weight: bool, device: torch.device) -> nn.Module:
    if not class_weight:
        return nn.CrossEntropyLoss()
    counts = np.bincount(np.asarray(labels), minlength=num_labels)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_labels * counts)
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))


def train_one_epoch(
    model: SentimentClassifier,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler,
    loss_fn: nn.Module,
    device: torch.device,
    max_grad_norm: float,
) -> float:
    model.train()
    losses: list[float] = []
    for batch in tqdm(loader, desc="train", leave=False):
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate_model(model: SentimentClassifier, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> dict:
    model.eval()
    losses: list[float] = []
    labels_all: list[int] = []
    preds_all: list[int] = []
    for batch in tqdm(loader, desc="eval", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        losses.append(float(loss_fn(logits, labels).item()))
        preds = torch.argmax(logits, dim=1)
        labels_all.extend(labels.cpu().tolist())
        preds_all.extend(preds.cpu().tolist())

    return {
        "val_loss": float(np.mean(losses)),
        "val_accuracy": float(accuracy_score(labels_all, preds_all)),
        "val_f1_macro": float(f1_score(labels_all, preds_all, average="macro")),
        "labels": labels_all,
        "preds": preds_all,
    }


def save_misclassified(
    val_texts: list[str],
    labels: list[int],
    preds: list[int],
    id2label: dict[int, str],
    out_path: Path,
) -> None:
    rows = []
    for text, label, pred in zip(val_texts, labels, preds):
        if label != pred:
            rows.append({"text": text, "label": id2label[label], "pred": id2label[pred]})
    if rows:
        pd.DataFrame(rows).to_csv(out_path, index=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the EE6405 BERT emotion classifier.")
    parser.add_argument("--data-path", default="data/dataset_long_format.csv")
    parser.add_argument("--output-dir", default="artifacts/sentiment")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--label-column", default="original_emotion", choices=["original_emotion", "emotion_type"])
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--early-stop", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--class-weight", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_long_dataset(args.data_path)
    train_df, label2id = build_sentiment_dataframe(raw_df, label_column=args.label_column)
    id2label = {idx: label for label, idx in label2id.items()}
    print(f"Loaded {len(train_df)} unique source texts with {len(label2id)} labels.")
    print(f"Labels: {label2id}")

    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)
    train_loader, val_loader, (val_texts, val_labels) = make_dataloaders(
        train_df,
        tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    device = resolve_device(args.device)
    model = SentimentClassifier(args.model_name, args.dropout, len(label2id)).to(device)
    loss_fn = build_loss(train_df["label_id"].tolist(), len(label2id), args.class_weight, device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = []
    best_score = -1.0
    patience = 0
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, args.max_grad_norm)
        metrics = evaluate_model(model, val_loader, loss_fn, device)
        row = {"epoch": epoch, "train_loss": train_loss, **{k: metrics[k] for k in ["val_loss", "val_accuracy", "val_f1_macro"]}}
        history.append(row)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_acc={metrics['val_accuracy']:.4f} "
            f"val_f1_macro={metrics['val_f1_macro']:.4f}"
        )

        if metrics["val_f1_macro"] > best_score:
            best_score = metrics["val_f1_macro"]
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "tokenizer_name": args.model_name,
                    "max_length": args.max_length,
                    "label2id": label2id,
                    "dropout": args.dropout,
                    "label_column": args.label_column,
                    "metrics": {k: metrics[k] for k in ["val_loss", "val_accuracy", "val_f1_macro"]},
                },
                best_path,
            )
            save_misclassified(val_texts, metrics["labels"], metrics["preds"], id2label, output_dir / "val_misclassified.csv")
            print(f"saved best checkpoint to {best_path}")
        else:
            patience += 1
            if patience >= args.early_stop:
                print(f"early stopping at epoch {epoch}")
                break

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    with (output_dir / "label2id.json").open("w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2, ensure_ascii=False)

    final_report = classification_report(
        metrics["labels"],
        metrics["preds"],
        target_names=[id2label[idx] for idx in sorted(id2label)],
        digits=4,
    )
    (output_dir / "classification_report.txt").write_text(final_report, encoding="utf-8")
    print(final_report)


if __name__ == "__main__":
    main()
