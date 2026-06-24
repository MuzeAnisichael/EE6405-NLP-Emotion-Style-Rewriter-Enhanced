"""Model definitions and inference helpers."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, BertModel, BertTokenizerFast, T5ForConditionalGeneration

from .data import format_rewrite_prompt


class SentimentClassifier(nn.Module):
    """BERT encoder with a dropout + linear classification head."""

    def __init__(self, pretrained_name: str = "bert-base-uncased", dropout_prob: float = 0.1, num_labels: int = 6):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_emb))


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_torch_checkpoint(path: str | Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_sentiment_model(
    checkpoint_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[SentimentClassifier, BertTokenizerFast, int, dict[int, str]]:
    """Load a sentiment checkpoint produced by train_sentiment.py."""

    resolved_device = resolve_device(device)
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Sentiment checkpoint not found: {path}")

    checkpoint = _load_torch_checkpoint(path, resolved_device)
    tokenizer_name = checkpoint.get("tokenizer_name", "bert-base-uncased")
    max_length = int(checkpoint.get("max_length", 128))
    label2id = {str(k): int(v) for k, v in checkpoint["label2id"].items()}
    id2label = {idx: label for label, idx in label2id.items()}

    model = SentimentClassifier(
        pretrained_name=tokenizer_name,
        dropout_prob=float(checkpoint.get("dropout", 0.1)),
        num_labels=len(label2id),
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_name)
    return model, tokenizer, max_length, id2label


@torch.no_grad()
def predict_emotion(
    text: str,
    model: SentimentClassifier,
    tokenizer: BertTokenizerFast,
    max_length: int,
    id2label: dict[int, str],
    device: str | torch.device | None = None,
) -> dict[str, object]:
    """Predict a single text's emotion label and class probabilities."""

    resolved_device = resolve_device(device)
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(resolved_device)
    attention_mask = encoded["attention_mask"].to(resolved_device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()
    pred_id = int(torch.argmax(probabilities).item())
    scores = {id2label[idx]: float(probabilities[idx].item()) for idx in sorted(id2label)}
    return {"label": id2label[pred_id], "score": scores[id2label[pred_id]], "scores": scores}


def load_t5_generator(
    model_path: str | Path,
    device: str | torch.device | None = None,
) -> tuple[T5ForConditionalGeneration, AutoTokenizer]:
    """Load a fine-tuned T5 rewriting model."""

    resolved_device = resolve_device(device)
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"T5 model path not found: {path}")

    model = T5ForConditionalGeneration.from_pretrained(path).to(resolved_device)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def rewrite_text(
    text: str,
    emotion: str,
    style: str,
    model: T5ForConditionalGeneration,
    tokenizer: AutoTokenizer,
    device: str | torch.device | None = None,
    max_new_tokens: int = 96,
    num_beams: int = 4,
) -> str:
    """Generate a style rewrite with the same prompt contract used for training."""

    resolved_device = resolve_device(device)
    prompt = format_rewrite_prompt(text, emotion, style)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(resolved_device)
    outputs = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
