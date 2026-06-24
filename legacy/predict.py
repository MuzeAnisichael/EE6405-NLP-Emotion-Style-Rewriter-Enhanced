# predict_sentiment.py
import argparse
import torch
import torch.nn as nn
from transformers import BertTokenizerFast, BertModel


class SentimentClassifier(nn.Module):
    """
    要和训练时的结构一致：BERT + Dropout + Linear(num_labels)
    """
    def __init__(self, pretrained_name="bert-base-uncased", dropout_prob=0.1, num_labels=2):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = out.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls_emb))
        return logits


def load_model(ckpt_path, device):
    """
    从训练保存的 .pt 里恢复：
    - model_state_dict
    - tokenizer_name
    - max_length
    - label2id
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    tokenizer_name = ckpt["tokenizer_name"]
    max_length = ckpt["max_length"]
    label2id = ckpt["label2id"]  # dict: emotion_str -> int

    # 反向映射：id -> emotion_str
    id2label = {v: k for k, v in label2id.items()}
    num_labels = len(label2id)

    model = SentimentClassifier(
        pretrained_name=tokenizer_name,
        dropout_prob=0.1,
        num_labels=num_labels
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_name)

    return model, tokenizer, max_length, id2label


@torch.no_grad()
def predict_one(text, model, tokenizer, max_length, id2label, device):
    # 编码
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt"
    )

    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    pred_id = torch.argmax(logits, dim=1).item()

    pred_label = id2label[pred_id]
    return pred_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="saved_model/best_model.pt")
    parser.add_argument("--text", type=str, default=None, help="要预测的单句文本")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, max_length, id2label = load_model(args.model-path, device)
    # ↑ 注意：如果你用的是 Python，变量名不能有连字符，要写 args.model_path
    # 我们改成下面这样 👇
    # （上面一行会报错，所以请看下面真正用的）

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="saved_model/best_model.pt")
    parser.add_argument("--text", type=str, default=None, help="要预测的单句文本")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 载入模型
    model, tokenizer, max_length, id2label = load_model(args.model_path, device)

    if args.text is not None:
        pred_label = predict_one(args.text, model, tokenizer, max_length, id2label, device)
        print(f"Input: {args.text}")
        print(f"Pred emotion: {pred_label}")
    else:
        # 交互模式
        print("No --text provided. Enter text to classify (CTRL+C to quit):")
        while True:
            try:
                line = input("> ").strip()
                if not line:
                    continue
                pred_label = predict_one(line, model, tokenizer, max_length, id2label, device)
                print(f"[{pred_label}]")
            except KeyboardInterrupt:
                break
