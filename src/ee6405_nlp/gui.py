"""Tkinter GUI for the EE6405 emotion/style rewriter."""

from __future__ import annotations

import argparse
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

from .models import load_sentiment_model, load_t5_generator, predict_emotion, resolve_device, rewrite_text


class EmotionStyleApp:
    def __init__(self, root: tk.Tk, sentiment_bundle, t5_bundle, device):
        self.root = root
        self.sentiment_bundle = sentiment_bundle
        self.t5_bundle = t5_bundle
        self.device = device
        self.result_queue: queue.Queue[tuple[str, object]] = queue.Queue()

        self.emotion_var = tk.StringVar(value="not predicted")
        self.style_var = tk.StringVar(value="formal")
        self.status_var = tk.StringVar(value="ready")
        self._build()
        self.root.after(100, self._poll_queue)

    def _build(self) -> None:
        self.root.title("EE6405 Emotion Style Rewriter")
        self.root.geometry("860x620")

        top = ttk.Frame(self.root, padding=12)
        top.pack(fill="both", expand=True)

        input_frame = ttk.LabelFrame(top, text="Input")
        input_frame.pack(fill="both", expand=True)
        self.input_text = scrolledtext.ScrolledText(input_frame, height=7, wrap=tk.WORD)
        self.input_text.pack(fill="both", expand=True, padx=8, pady=8)

        controls = ttk.Frame(top)
        controls.pack(fill="x", pady=8)
        ttk.Label(controls, text="Style").pack(side="left")
        style_box = ttk.Combobox(
            controls,
            textvariable=self.style_var,
            values=["conversational", "poetic", "formal", "narrative"],
            state="readonly",
            width=18,
        )
        style_box.pack(side="left", padx=(8, 16))
        ttk.Label(controls, text="Emotion").pack(side="left")
        ttk.Label(controls, textvariable=self.emotion_var, width=18).pack(side="left", padx=(8, 16))

        self.predict_button = ttk.Button(controls, text="Predict Emotion", command=self.predict_emotion)
        self.predict_button.pack(side="right", padx=4)
        self.rewrite_button = ttk.Button(controls, text="Rewrite", command=self.rewrite)
        self.rewrite_button.pack(side="right", padx=4)

        output_frame = ttk.LabelFrame(top, text="Output")
        output_frame.pack(fill="both", expand=True)
        self.output_text = scrolledtext.ScrolledText(output_frame, height=10, wrap=tk.WORD)
        self.output_text.pack(fill="both", expand=True, padx=8, pady=8)

        status = ttk.Frame(top)
        status.pack(fill="x", pady=(8, 0))
        ttk.Label(status, textvariable=self.status_var).pack(anchor="w")

    def _set_busy(self, busy: bool, status: str) -> None:
        state = "disabled" if busy else "normal"
        self.predict_button.configure(state=state)
        self.rewrite_button.configure(state=state)
        self.status_var.set(status)

    def _input(self) -> str:
        return self.input_text.get("1.0", tk.END).strip()

    def _write_output(self, text: str) -> None:
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, text)

    def predict_emotion(self) -> None:
        text = self._input()
        if not text:
            messagebox.showwarning("Missing input", "Enter text first.")
            return
        self._set_busy(True, "predicting emotion")
        threading.Thread(target=self._predict_worker, args=(text,), daemon=True).start()

    def _predict_worker(self, text: str) -> None:
        try:
            model, tokenizer, max_length, id2label = self.sentiment_bundle
            result = predict_emotion(text, model, tokenizer, max_length, id2label, self.device)
            self.result_queue.put(("prediction", result))
        except Exception as exc:
            self.result_queue.put(("error", exc))

    def rewrite(self) -> None:
        text = self._input()
        if not text:
            messagebox.showwarning("Missing input", "Enter text first.")
            return
        emotion = self.emotion_var.get()
        if emotion == "not predicted":
            self.predict_emotion()
            self.root.after(700, self.rewrite)
            return
        self._set_busy(True, "rewriting")
        threading.Thread(target=self._rewrite_worker, args=(text, emotion, self.style_var.get()), daemon=True).start()

    def _rewrite_worker(self, text: str, emotion: str, style: str) -> None:
        try:
            model, tokenizer = self.t5_bundle
            result = rewrite_text(text, emotion, style, model, tokenizer, self.device)
            self.result_queue.put(("rewrite", result))
        except Exception as exc:
            self.result_queue.put(("error", exc))

    def _poll_queue(self) -> None:
        try:
            kind, payload = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_queue)
            return

        if kind == "prediction":
            label = str(payload["label"])
            self.emotion_var.set(label)
            self._write_output(f"Predicted emotion: {label}\nConfidence: {payload['score']:.4f}")
            self._set_busy(False, "ready")
        elif kind == "rewrite":
            self._write_output(str(payload))
            self._set_busy(False, "ready")
        else:
            self._set_busy(False, "error")
            messagebox.showerror("Error", str(payload))

        self.root.after(100, self._poll_queue)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the EE6405 Tkinter GUI.")
    parser.add_argument("--sentiment-model", default="artifacts/sentiment/best_model.pt")
    parser.add_argument("--t5-model", default="artifacts/t5/final_model")
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    missing = [path for path in [args.sentiment_model, args.t5_model] if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Required model artifact missing: {missing}")

    device = resolve_device(args.device)
    sentiment_bundle = load_sentiment_model(args.sentiment_model, device)
    t5_bundle = load_t5_generator(args.t5_model, device)

    root = tk.Tk()
    EmotionStyleApp(root, sentiment_bundle, t5_bundle, device)
    root.mainloop()


if __name__ == "__main__":
    main()
