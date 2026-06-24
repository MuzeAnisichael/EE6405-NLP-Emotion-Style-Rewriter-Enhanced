"""Fine-tune T5 for emotion-aware style rewriting."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    T5ForConditionalGeneration,
)

from .data import build_generator_dataframe, load_long_dataset


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune T5 for EE6405 emotion-aware style rewriting.")
    parser.add_argument("--data-path", default="data/dataset_long_format.csv")
    parser.add_argument("--output-dir", default="artifacts/t5")
    parser.add_argument("--base-model", default="t5-small")
    parser.add_argument("--emotion-column", default="emotion_type", choices=["emotion_type", "original_emotion"])
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--limit-rows", type=int, default=None, help="Optional smoke-test row limit before splitting.")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 when running on CUDA.")
    return parser.parse_args(argv)


def build_datasets(args: argparse.Namespace) -> tuple[DatasetDict, pd.DataFrame]:
    raw_df = load_long_dataset(args.data_path)
    gen_df = build_generator_dataframe(raw_df, emotion_column=args.emotion_column)
    if args.limit_rows:
        gen_df = gen_df.sample(n=min(args.limit_rows, len(gen_df)), random_state=args.seed).reset_index(drop=True)

    stratify = gen_df["style"] if gen_df["style"].nunique() > 1 else None
    train_df, val_df = train_test_split(
        gen_df,
        test_size=args.val_ratio,
        random_state=args.seed,
        stratify=stratify,
    )
    train_ds = Dataset.from_pandas(train_df[["input_text", "target_text"]].reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df[["input_text", "target_text"]].reset_index(drop=True))
    return DatasetDict({"train": train_ds, "validation": val_ds}), gen_df


def tokenize_datasets(dataset_dict: DatasetDict, tokenizer, args: argparse.Namespace) -> DatasetDict:
    def preprocess(examples):
        model_inputs = tokenizer(
            examples["input_text"],
            max_length=args.max_input_length,
            truncation=True,
        )
        try:
            labels = tokenizer(
                text_target=examples["target_text"],
                max_length=args.max_target_length,
                truncation=True,
            )
        except TypeError:
            with tokenizer.as_target_tokenizer():
                labels = tokenizer(
                    examples["target_text"],
                    max_length=args.max_target_length,
                    truncation=True,
                )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset_dict.map(preprocess, batched=True, remove_columns=dataset_dict["train"].column_names)


def make_training_args(args: argparse.Namespace) -> Seq2SeqTrainingArguments:
    training_kwargs = {
        "output_dir": str(Path(args.output_dir) / "checkpoints"),
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.train_batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.epochs,
        "save_strategy": "epoch",
        "save_total_limit": args.save_total_limit,
        "logging_steps": 50,
        "report_to": "none",
        "fp16": args.fp16,
        "predict_with_generate": False,
    }
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        training_kwargs["eval_strategy"] = "epoch"
    else:
        training_kwargs["evaluation_strategy"] = "epoch"
    return Seq2SeqTrainingArguments(**training_kwargs)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_dict, gen_df = build_datasets(args)
    print(f"Loaded {len(gen_df)} generator prompt/target pairs.")
    print(f"Train rows: {len(dataset_dict['train'])}; validation rows: {len(dataset_dict['validation'])}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenized = tokenize_datasets(dataset_dict, tokenizer, args)
    model = T5ForConditionalGeneration.from_pretrained(args.base_model)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    trainer = Seq2SeqTrainer(
        model=model,
        args=make_training_args(args),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
    )
    trainer.train()

    final_model_dir = output_dir / "final_model"
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    metadata = {
        "base_model": args.base_model,
        "emotion_column": args.emotion_column,
        "prompt_contract": "emotion: {emotion}, rewrite as {style}: {text}",
        "rows": int(len(gen_df)),
        "final_model_dir": str(final_model_dir),
    }
    (output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved final model to {final_model_dir}")


if __name__ == "__main__":
    main()
