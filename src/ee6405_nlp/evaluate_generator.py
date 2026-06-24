"""Evaluate a fine-tuned T5 rewriting model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoTokenizer, T5ForConditionalGeneration

from .data import build_generator_dataframe, load_long_dataset
from .models import resolve_device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned EE6405 T5 rewriting model.")
    parser.add_argument("--model-path", default="artifacts/t5/final_model")
    parser.add_argument("--data-path", default="data/dataset_long_format.csv")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--emotion-column", default="emotion_type", choices=["emotion_type", "original_emotion"])
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--with-bertscore", action="store_true")
    parser.add_argument("--with-sbert", action="store_true")
    return parser.parse_args(argv)


def load_validation_frame(args: argparse.Namespace) -> pd.DataFrame:
    raw_df = load_long_dataset(args.data_path)
    gen_df = build_generator_dataframe(raw_df, emotion_column=args.emotion_column)
    stratify = gen_df["style"] if gen_df["style"].nunique() > 1 else None
    _, val_df = train_test_split(gen_df, test_size=args.val_ratio, random_state=args.seed, stratify=stratify)
    if args.sample_size:
        val_df = val_df.sample(n=min(args.sample_size, len(val_df)), random_state=args.seed)
    return val_df.reset_index(drop=True)


@torch.no_grad()
def generate_predictions(model, tokenizer, val_df: pd.DataFrame, args: argparse.Namespace, device: torch.device) -> list[str]:
    predictions = []
    for input_text in tqdm(val_df["input_text"].tolist(), desc="generate"):
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_input_length,
        ).to(device)
        output_ids = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            early_stopping=True,
        )
        predictions.append(tokenizer.decode(output_ids[0], skip_special_tokens=True))
    return predictions


def normalize_for_metric(text: str) -> str:
    return "\n".join(str(text).split())


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    val_df = load_validation_frame(args)
    model = T5ForConditionalGeneration.from_pretrained(args.model_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model.eval()

    predictions = generate_predictions(model, tokenizer, val_df, args, device)
    references = val_df["target_text"].tolist()
    metric_predictions = [normalize_for_metric(item) for item in predictions]
    metric_references = [normalize_for_metric(item) for item in references]

    rouge = evaluate.load("rouge").compute(
        predictions=metric_predictions,
        references=metric_references,
        use_stemmer=True,
    )
    bleu = evaluate.load("bleu").compute(
        predictions=metric_predictions,
        references=[[item] for item in metric_references],
    )
    metrics = {
        "rows": int(len(val_df)),
        "rouge": {key: round(float(value) * 100, 4) for key, value in rouge.items()},
        "bleu": round(float(bleu["bleu"]) * 100, 4),
    }

    if args.with_bertscore:
        bertscore = evaluate.load("bertscore").compute(
            predictions=metric_predictions,
            references=metric_references,
            lang="en",
            device=str(device),
        )
        metrics["bertscore_f1"] = round(float(np.mean(bertscore["f1"])) * 100, 4)

    if args.with_sbert:
        from sentence_transformers import SentenceTransformer, util

        sbert_model = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
        pred_embeddings = sbert_model.encode(metric_predictions, convert_to_tensor=True, show_progress_bar=True)
        ref_embeddings = sbert_model.encode(metric_references, convert_to_tensor=True, show_progress_bar=True)
        metrics["sbert_cosine"] = round(float(torch.diag(util.cos_sim(pred_embeddings, ref_embeddings)).mean()) * 100, 4)

    result_df = val_df.copy()
    result_df["prediction"] = predictions
    result_df.to_csv(output_dir / "predictions.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
