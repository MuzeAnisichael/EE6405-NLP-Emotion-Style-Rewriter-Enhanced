import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

print("--- [IMPORTS] Importing all evaluation libraries... ---")
import pandas as pd
import torch
import evaluate
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, T5ForConditionalGeneration

try:
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    print("!!! Error: 'sentence-transformers' not found. Please run: pip install sentence-transformers")
    exit()

try:
    pass 
except ImportError:
    print("!!! Error: 'evaluate' not found. Please run: pip install evaluate")
    exit()


# --- [Configuration] ---
SAVED_MODEL_PATH = "final_model"
DATA_FILE_PATH = 'train_small_by_style_20pct.xlsx'
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"--- Configuration ---")
print(f"Device: {DEVICE}")
print(f"Model Path: {SAVED_MODEL_PATH}")
print(f"Data Path: {DATA_FILE_PATH}")
print("-----------")

# -------------------------
# Step 1: Load Validation Data
# -------------------------
def load_validation_data(file_path):
    print(f"\n--- Step 1: Loading data '{file_path}'... ---")
    try:
        df = pd.read_excel(file_path)
    except FileNotFoundError:
        print(f"!!! Error: Data file not found '{file_path}'")
        exit()
    except Exception as e:
        print(f"!!! Error: Could not read Excel file. Is openpyxl installed?")
        print("Error details:", e)
        exit()

    df['input_text'] = df.apply(
        lambda row: f"emotion: {row['original_emotion']}, rewrite as {row['style']}: {row['original_text']}",
        axis=1
    )
    df = df.rename(columns={'rewritten_text': 'target_text'})

    _, val_df = train_test_split(df, test_size=0.1, random_state=42)
    print(f"Data split, acquired {len(val_df)} validation samples.")

    val_dataset = Dataset.from_pandas(val_df[['input_text', 'target_text']])
    return val_dataset

# -------------------------
# Step 2: Load Fine-tuned Model
# -------------------------
def load_finetuned_model(model_path):
    print(f"\n--- Step 2: Loading fine-tuned model... ---")
    if not os.path.exists(model_path):
        print(f"!!! Error: Model path not found '{model_path}'")
        exit()
        
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    print("--- Model and Tokenizer loaded successfully. ---")
    return model, tokenizer

# -------------------------
# Step 3: Run Evaluation
# -------------------------
def run_evaluation(model, tokenizer, val_dataset):
    print("\n--- Step 3: Starting evaluation on validation set (ROUGE, BLEU, BERTScore, SBERT) ---")

    print("--- Loading all evaluation metrics... ---")
    rouge_metric = evaluate.load("rouge")
    bleu_metric = evaluate.load("bleu")
    
    try:
        bertscore_metric = evaluate.load("bertscore")
    except Exception as e:
        print(f"!!! Error: Could not load BERTScore.")
        print("Please ensure: pip install bert-score")
        print(f"Details: {e}")
        exit()

    sbert_model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
    print("--- All metrics loaded. ---")

    predictions = []
    references_for_rouge = [] 
    references_for_bleu = []  
    
    print(f"--- Generating {len(val_dataset)} predictions using T5 model... ---")
    for idx, example in enumerate(val_dataset):
        input_text = example["input_text"]
        target_text = example["target_text"]

        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(DEVICE)

        with torch.no_grad():
            output_ids = model.generate(
                inputs.input_ids,
                max_length=128,
                num_beams=4,
                early_stopping=True
            )

        decoded_pred = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        decoded_pred_norm = "\n".join(decoded_pred.split())
        target_text_norm = "\n".join(target_text.split())

        predictions.append(decoded_pred_norm)
        references_for_rouge.append(target_text_norm)
        references_for_bleu.append([target_text_norm])

        if (idx + 1) % 100 == 0:
            print(f"Generated {idx + 1} / {len(val_dataset)} predictions...")

    print("--- T5 prediction generation complete. Starting batch metric calculation... ---")

    # -------------------------
    # (A) Calculate ROUGE
    # -------------------------
    print("\n--- [Evaluation Result (A): ROUGE] ---")
    rouge_result = rouge_metric.compute(
        predictions=predictions,
        references=references_for_rouge,
        use_stemmer=True
    )
    rouge_result_pct = {key: round(value * 100, 4) for key, value in rouge_result.items()}
    for k, v in rouge_result_pct.items():
        print(f"{k}: {v}")

    # -------------------------
    # (B) Calculate BLEU
    # -------------------------
    print("\n--- [Evaluation Result (B): BLEU] ---")
    bleu_result = bleu_metric.compute(
        predictions=predictions,
        references=references_for_bleu
    )
    bleu_score_100 = round(bleu_result['bleu'] * 100, 4)
    print(f"BLEU Score (0-100): {bleu_score_100}")

    # -------------------------
    # (C) Calculate BERTScore
    # -------------------------
    print("\n--- [Evaluation Result (C): BERTScore (Content Preservation)] ---")
    print("--- Calculating BERTScore (this may take a few minutes)... ---")
    bertscore_result = bertscore_metric.compute(
        predictions=predictions,
        references=references_for_rouge,
        lang="en", 
        device=DEVICE
    )
    avg_bertscore_f1 = np.mean(bertscore_result['f1']) * 100
    print(f"BERTScore (Average F1 - 0-100): {round(avg_bertscore_f1, 4)}")

    # -------------------------
    # (D) Calculate SBERT
    # -------------------------
    print("\n--- [Evaluation Result (D): SBERT (Content Preservation)] ---")
    print("--- 1. Encoding (Embedding) SBERT vectors... ---")
    embeddings_pred = sbert_model.encode(
        predictions, 
        convert_to_tensor=True, 
        show_progress_bar=True
    )
    embeddings_ref = sbert_model.encode(
        references_for_rouge, 
        convert_to_tensor=True, 
        show_progress_bar=True
    )
    
    print("--- 2. Calculating cosine similarity... ---")
    cosine_scores_matrix = util.cos_sim(embeddings_pred, embeddings_ref)
    
    sbert_scores_diag = torch.diag(cosine_scores_matrix)
    
    avg_sbert_score = (torch.mean(sbert_scores_diag).item()) * 100
    print(f"SBERT Average Cosine Similarity (0-100): {round(avg_sbert_score, 4)}")


    print("\n--- All evaluations complete ---")

# -------------------------
# Main execution
# -------------------------
if __name__ == '__main__':
    print("--- [Starting standalone evaluation script] ---")
    
    validation_dataset = load_validation_data(DATA_FILE_PATH)
    
    model, tokenizer = load_finetuned_model(SAVED_MODEL_PATH)
    
    run_evaluation(model, tokenizer, validation_dataset)
    
    print("\n--- [Evaluation script execution complete] ---")