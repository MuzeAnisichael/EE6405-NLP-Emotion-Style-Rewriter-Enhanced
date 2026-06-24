"""Command-line inference for classification and rewriting."""

from __future__ import annotations

import argparse
from pathlib import Path

from .models import (
    load_sentiment_model,
    load_t5_generator,
    predict_emotion,
    resolve_device,
    rewrite_text,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict emotion and optionally rewrite text with T5.")
    parser.add_argument("--text", default=None, help="Text to process. Omit for interactive mode.")
    parser.add_argument("--sentiment-model", default="artifacts/sentiment/best_model.pt")
    parser.add_argument("--t5-model", default="artifacts/t5/final_model")
    parser.add_argument("--style", default="formal", choices=["conversational", "poetic", "formal", "narrative"])
    parser.add_argument("--emotion", default=None, help="Override predicted emotion for rewriting.")
    parser.add_argument("--classify-only", action="store_true")
    parser.add_argument("--rewrite-only", action="store_true")
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


class InferenceRuntime:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = resolve_device(args.device)
        self.sentiment = None
        self.generator = None

        if not args.rewrite_only and Path(args.sentiment_model).exists():
            self.sentiment = load_sentiment_model(args.sentiment_model, self.device)
        if not args.classify_only and Path(args.t5_model).exists():
            self.generator = load_t5_generator(args.t5_model, self.device)

    def run_once(self, text: str) -> dict[str, object]:
        emotion = self.args.emotion
        classification = None
        rewrite = None

        if not self.args.rewrite_only:
            if self.sentiment is None:
                raise FileNotFoundError(f"Sentiment model not found: {self.args.sentiment_model}")
            model, tokenizer, max_length, id2label = self.sentiment
            classification = predict_emotion(text, model, tokenizer, max_length, id2label, self.device)
            emotion = emotion or str(classification["label"])

        if not self.args.classify_only:
            if self.generator is None:
                raise FileNotFoundError(f"T5 model not found: {self.args.t5_model}")
            if not emotion:
                raise ValueError("An emotion is required for rewrite-only mode. Pass --emotion.")
            model, tokenizer = self.generator
            rewrite = rewrite_text(text, emotion, self.args.style, model, tokenizer, self.device)

        return {"text": text, "emotion": emotion, "classification": classification, "rewrite": rewrite}


def print_result(result: dict[str, object]) -> None:
    print(f"Input: {result['text']}")
    if result["classification"]:
        cls = result["classification"]
        print(f"Emotion: {cls['label']} ({cls['score']:.4f})")
    elif result["emotion"]:
        print(f"Emotion: {result['emotion']}")
    if result["rewrite"]:
        print(f"Rewrite: {result['rewrite']}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    runtime = InferenceRuntime(args)
    if args.text:
        print_result(runtime.run_once(args.text))
        return

    print("Interactive mode. Enter an empty line to quit.")
    while True:
        text = input("> ").strip()
        if not text:
            break
        print_result(runtime.run_once(text))


if __name__ == "__main__":
    main()
