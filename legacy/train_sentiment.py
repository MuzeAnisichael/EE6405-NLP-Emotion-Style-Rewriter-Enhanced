# train_sentiment.py
import os
import json
import random
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformers import (
    BertTokenizerFast, BertModel,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW

from dataset import SentimentDataset
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, classification_report
from collections import Counter


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SentimentClassifier(nn.Module):
    def __init__(self, pretrained_name="bert-base-uncased", dropout_prob=0.1, num_labels=2):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None, loss_fn=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls_emb))

        loss = None
        if labels is not None and loss_fn is not None:
            loss = loss_fn(logits, labels)
        return logits, loss


def load_train_dataframe(train_path):
    """
    有表头版本：
    - 第二列: dair_ai_id
    - 第三列: original_text
    - 第四列: original_emotion
    只保留这三列，并按 dair_ai_id 去重（保留第一次）
    """
    df_raw = pd.read_csv(train_path)  # 有表头
    required_cols = ["dair_ai_id", "original_text", "original_emotion"]
    for c in required_cols:
        if c not in df_raw.columns:
            raise ValueError(f"数据集中缺少必须列: {c}")

    # 只取需要的列
    df = df_raw[required_cols].copy()
    df.columns = ["id", "reviews", "label_raw"]

    # 同一个 id 只保留第一次
    df = df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)

    # 基础清洗
    df["reviews"] = df["reviews"].astype(str).fillna("").str.strip()
    df["label_raw"] = df["label_raw"].astype(str).fillna("").str.strip()

    # 构建多类标签映射
    unique_labels = sorted(df["label_raw"].unique())
    label2id = {lab: i for i, lab in enumerate(unique_labels)}
    df["sentiments"] = df["label_raw"].map(label2id).astype(int)

    return df, label2id


def make_dataloaders(df, tokenizer, max_length, batch_size, val_ratio, seed=1234):
    texts = df["reviews"].tolist()
    labels = df["sentiments"].tolist()
    labels_np = np.array(labels)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(texts, labels_np))

    texts_train = [texts[i] for i in train_idx]
    labels_train = [labels[i] for i in train_idx]
    texts_val = [texts[i] for i in val_idx]
    labels_val = [labels[i] for i in val_idx]

    train_ds = SentimentDataset(texts_train, labels_train, tokenizer, max_length, is_test=False)
    val_ds = SentimentDataset(texts_val, labels_val, tokenizer, max_length, is_test=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, (texts_val, labels_val)


def build_loss_fn(labels, num_labels: int, use_class_weight: bool):
    if not use_class_weight:
        return nn.CrossEntropyLoss()

    counter = Counter(labels)
    total = sum(counter.values())
    weights = []
    for c in range(num_labels):
        cnt = counter.get(c, 1)
        w = total / (num_labels * cnt)
        weights.append(w)
    weight = torch.tensor(weights, dtype=torch.float32)
    return nn.CrossEntropyLoss(weight=weight)


def train_one_epoch(model, dataloader, optimizer, scheduler, device, loss_fn, max_grad_norm=1.0):
    model.train()
    all_losses = []
    for batch in tqdm(dataloader, desc="Train", leave=False):
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits, loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            loss_fn=loss_fn
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        all_losses.append(loss.item())

    return float(np.mean(all_losses))


@torch.no_grad()
def eval_model(model, dataloader, device, loss_fn):
    model.eval()
    all_labels, all_preds, all_losses = [], [], []

    for batch in tqdm(dataloader, desc="Eval", leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits, _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
            loss_fn=None
        )

        loss = loss_fn(logits, labels)
        all_losses.append(loss.item())

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return {
        "val_loss": float(np.mean(all_losses)),
        "val_acc": acc,
        "val_f1_macro": f1,
        "labels": all_labels,
        "preds": all_preds
    }


def maybe_save_misclass_examples(val_texts, labels, preds, out_dir, top_k=50):
    df_err = []
    for t, y, p in zip(val_texts, labels, preds):
        if y != p:
            df_err.append({"review": t, "label": y, "pred": p})
    if df_err:
        df_err = pd.DataFrame(df_err)
        df_err.head(top_k).to_csv(os.path.join(out_dir, "val_misclassified.csv"), index=False)


def main(args):
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading dataset ...")
    df, label2id = load_train_dataframe(args.train_path)
    num_labels = len(label2id)
    print(f"Num samples = {len(df)}")
    print(f"Num labels = {num_labels}, label2id = {label2id}")

    print("Loading tokenizer ...")
    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)

    print("Building dataloaders ...")
    train_loader, val_loader, (val_texts, val_labels) = make_dataloaders(
        df, tokenizer, args.max_length, args.batch_size, args.val_ratio, seed=args.seed
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Building model ...")
    model = SentimentClassifier(
        pretrained_name=args.model_name,
        dropout_prob=args.dropout,
        num_labels=num_labels
    ).to(device)

    loss_fn = build_loss_fn(df["sentiments"].tolist(), num_labels, use_class_weight=args.class_weight).to(device)

    num_training_steps = len(train_loader) * args.epochs
    num_warmup = int(args.warmup_ratio * num_training_steps)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup, num_training_steps=num_training_steps
    )

    best_metric = -1.0
    best_path = os.path.join(args.out_dir, "best_model.pt")
    history, patience_counter = [], 0

    print("Start training ...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, loss_fn, max_grad_norm=args.max_grad_norm
        )

        metrics = eval_model(model, val_loader, device, loss_fn)

        print(f"[Epoch {epoch}] "
              f"train_loss={train_loss:.4f} "
              f"val_loss={metrics['val_loss']:.4f} "
              f"val_acc={metrics['val_acc']:.4f} "
              f"val_f1_macro={metrics['val_f1_macro']:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics["val_loss"],
            "val_acc": metrics["val_acc"],
            "val_f1_macro": metrics["val_f1_macro"]
        })

        current = (metrics["val_f1_macro"], metrics["val_acc"])
        if current > (best_metric, -1.0):
            best_metric = metrics["val_f1_macro"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "tokenizer_name": args.model_name,
                "max_length": args.max_length,
                "label2id": label2id
            }, best_path)
            patience_counter = 0
            print(f"  -> New best saved to {best_path} (val_f1_macro={best_metric:.4f})")
            maybe_save_misclass_examples(val_texts, metrics["labels"], metrics["preds"], args.out_dir, top_k=100)
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    pd.DataFrame(history).to_csv(os.path.join(args.out_dir, "training_log.csv"), index=False)

    print("\nValidation classification report (last-epoch):")
    print(classification_report(metrics["labels"], metrics["preds"], digits=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, default="train.csv")
    parser.add_argument("--out_dir", type=str, default="saved_model")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased")

    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--early_stop", type=int, default=2, help="patience for early stopping")

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--class_weight", action="store_true", help="use class-weighted CE loss if set")
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()
    main(args)
