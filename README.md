# EE6405 NLP Emotion Style Rewriter

Enhanced public version of an EE6405 NLP coursework project for emotion
classification and emotion-aware style rewriting.

## Project identity and timeline

This is an EE6405 project. The original coursework version was completed in
November 2025. This repository is a later enhanced version that cleans up the
code, fixes broken paths, adds reusable command-line entry points, and documents
the training and evaluation workflow. The repository history is not backdated.

## What the project does

The project has two connected NLP tasks:

1. Emotion classification: fine-tune a BERT classifier to detect an input
   sentence's emotion.
2. Style rewriting: fine-tune a T5 generator to rewrite the sentence in a target
   style while conditioning on emotion.

Supported rewrite styles are:

- `conversational`
- `poetic`
- `formal`
- `narrative`

The enhanced version uses the dataset's fine-grained `emotion_type` column for
T5 prompts by default. This avoids the original issue where the same
`original_emotion + style + text` prompt could map to several different target
rewrites.

## Repository layout

```text
data/
  dataset_long_format.csv        # long-format project dataset
legacy/
  *.py                           # original scripts kept for traceability
src/ee6405_nlp/
  data.py                        # dataset loading and prompt construction
  models.py                      # BERT/T5 model helpers
  train_sentiment.py             # BERT classifier training CLI
  train_generator.py             # T5 generator training CLI
  evaluate_generator.py          # ROUGE/BLEU/BERTScore/SBERT evaluation CLI
  predict.py                     # command-line inference
  gui.py                         # Tkinter GUI
```

Generated model artifacts are intentionally not committed. Train locally and
store them under `artifacts/`.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For optional BERTScore and SBERT evaluation:

```bash
python -m pip install -e ".[semantic]"
```

## Dataset

The included long-format dataset contains these key columns:

- `dair_ai_id`
- `original_text`
- `original_emotion`
- `emotion_type`
- `style`
- `rewritten_text`

The training commands default to:

```text
data/dataset_long_format.csv
```

CSV and Excel files are both supported.

## Train the BERT emotion classifier

```bash
ee6405-train-sentiment ^
  --data-path data/dataset_long_format.csv ^
  --output-dir artifacts/sentiment ^
  --label-column original_emotion ^
  --epochs 4
```

The best checkpoint is saved to:

```text
artifacts/sentiment/best_model.pt
```

Use `--label-column emotion_type` if you want a 19-class fine-grained classifier.

## Train the T5 style rewriter

```bash
ee6405-train-generator ^
  --data-path data/dataset_long_format.csv ^
  --output-dir artifacts/t5 ^
  --emotion-column emotion_type ^
  --epochs 5
```

The final generator is saved to:

```text
artifacts/t5/final_model
```

For a quick smoke test, train on a small subset:

```bash
ee6405-train-generator --limit-rows 200 --epochs 1
```

## Evaluate the generator

```bash
ee6405-evaluate-generator ^
  --model-path artifacts/t5/final_model ^
  --data-path data/dataset_long_format.csv ^
  --output-dir outputs/evaluation
```

By default this writes ROUGE and BLEU metrics. Add semantic metrics when the
optional dependencies are installed:

```bash
ee6405-evaluate-generator --with-bertscore --with-sbert
```

## Run inference

Classify and rewrite one sentence:

```bash
ee6405-predict ^
  --text "I am glad to see everyone today." ^
  --style poetic
```

Classification only:

```bash
ee6405-predict --text "I am worried about the exam." --classify-only
```

Rewrite with a manually supplied emotion:

```bash
ee6405-predict ^
  --text "I am worried about the exam." ^
  --rewrite-only ^
  --emotion fear ^
  --style formal
```

## Launch the GUI

After training both models:

```bash
ee6405-gui ^
  --sentiment-model artifacts/sentiment/best_model.pt ^
  --t5-model artifacts/t5/final_model
```

## Notes on the enhanced version

Compared with the original coursework scripts, this version:

- fixes missing default file paths by using the committed CSV dataset;
- supports CSV and Excel input;
- separates training, evaluation, inference, and GUI code into a package;
- adds console commands through `pyproject.toml`;
- stores generated checkpoints under ignored `artifacts/`;
- keeps original scripts under `legacy/` for traceability;
- documents the EE6405 project identity and original November 2025 completion
  timeline.
