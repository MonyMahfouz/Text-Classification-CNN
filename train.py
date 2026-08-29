"""
Text Classification — CNN with Word Embeddings (PyTorch)
============================================================
A Kim-CNN style text classifier: an embedding layer followed by
multiple parallel 1D convolutions (different kernel widths) + max-pooling,
then a fully connected classification head.

Usage:
    python train.py --data data/news.csv --epochs 5

Expects a CSV with columns: text,label
If --data is missing, a bundled synthetic 4-class news-topic dataset is
generated (data/news_sample.csv) so the pipeline runs end-to-end.

For real results, use e.g. the AG News dataset:
https://huggingface.co/datasets/ag_news
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def generate_sample_data(path, seed=42):
    rng = np.random.default_rng(seed)
    topics = {
        "world": ["government", "election", "president", "war", "treaty", "nation", "diplomat", "border"],
        "sports": ["match", "goal", "championship", "player", "coach", "tournament", "score", "league"],
        "business": ["stock", "market", "company", "profit", "investor", "economy", "trade", "revenue"],
        "sci_tech": ["software", "researcher", "algorithm", "spacecraft", "chip", "startup", "robot", "data"],
    }
    rows = []
    for label, words in topics.items():
        for _ in range(150):
            n_words = rng.integers(6, 12)
            sentence = " ".join(rng.choice(words, size=n_words))
            rows.append((sentence, label))
    df = pd.DataFrame(rows, columns=["text", "label"])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.to_csv(path, index=False)
    print(f"[info] Generated synthetic dataset -> {path}")
    return df


def load_data(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    sample_path = os.path.join(os.path.dirname(__file__), "data", "news_sample.csv")
    df = generate_sample_data(sample_path) if not os.path.exists(sample_path) else pd.read_csv(sample_path)
    print(f"[info] '{path}' not found — using bundled sample dataset: {sample_path}")
    return df


def tokenize(text):
    return re.findall(r"[a-zA-Z']+", text.lower())


def build_vocab(texts, min_freq=1, max_vocab=20000):
    counter = Counter(tok for t in texts for tok in tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.most_common(max_vocab):
        if freq >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode(text, vocab, max_len):
    ids = [vocab.get(tok, vocab["<unk>"]) for tok in tokenize(text)][:max_len]
    ids += [vocab["<pad>"]] * (max_len - len(ids))
    return ids


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.data = [torch.tensor(encode(t, vocab, max_len), dtype=torch.long) for t in texts]
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, num_classes=4, kernel_sizes=(3, 4, 5), num_filters=100):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # (batch, embed_dim, seq_len)
        pooled = [torch.relu(conv(emb)).max(dim=2)[0] for conv in self.convs]
        cat = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(cat))


def train(data_path, epochs, batch_size, lr, max_len, outdir):
    df = load_data(data_path)
    classes = sorted(df["label"].unique())
    label2id = {c: i for i, c in enumerate(classes)}
    df["label_id"] = df["label"].map(label2id)

    n = len(df)
    split = int(n * 0.8)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    train_df, val_df = df.iloc[:split], df.iloc[split:]

    vocab = build_vocab(train_df["text"])
    train_ds = TextDataset(train_df["text"], train_df["label_id"], vocab, max_len)
    val_ds = TextDataset(val_df["text"], val_df["label_id"], vocab, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TextCNN(vocab_size=len(vocab), num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    for epoch in range(epochs):
        model.train()
        tot_loss, tot_correct, tot = 0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * x.size(0)
            tot_correct += (out.argmax(1) == y).sum().item()
            tot += x.size(0)
        train_loss, train_acc = tot_loss / tot, tot_correct / tot

        model.eval()
        v_loss, v_correct, v_tot = 0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss = criterion(out, y)
                v_loss += loss.item() * x.size(0)
                v_correct += (out.argmax(1) == y).sum().item()
                v_tot += x.size(0)
        val_loss, val_acc = v_loss / v_tot, v_correct / v_tot

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    os.makedirs(outdir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(outdir, "textcnn.pt"))
    with open(os.path.join(outdir, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    with open(os.path.join(outdir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nSaved model + vocab + history -> {outdir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/news.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_len", type=int, default=20)
    parser.add_argument("--outdir", type=str, default="outputs")
    args = parser.parse_args()
    train(args.data, args.epochs, args.batch_size, args.lr, args.max_len, args.outdir)
