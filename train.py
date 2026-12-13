"""
Step 4: Train the LSTM on the preprocessed note sequences.

Builds sliding-window training examples: given SEQ_LEN tokens, predict the
next token. Trains with cross-entropy loss (standard for next-token
classification) and saves the trained weights + vocabulary mappings so
generate.py can load them later without retraining.
"""

import argparse
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import MusicLSTM

DATA_DIR = Path(__file__).parent / "data"
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

SEQ_LEN = 24          # how many previous tokens the model sees
BATCH_SIZE = 64
EPOCHS = 60
LEARNING_RATE = 0.002


class NoteSequenceDataset(Dataset):
    """Sliding-window (input_seq -> next_token) pairs across all pieces."""

    def __init__(self, sequences: list, token_to_idx: dict, seq_len: int):
        self.examples = []
        for seq in sequences:
            indices = [token_to_idx[tok] for tok in seq]
            for i in range(len(indices) - seq_len):
                x = indices[i:i + seq_len]
                y = indices[i + 1:i + seq_len + 1]  # next-token targets, same length as x
                self.examples.append((x, y))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        x, y = self.examples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def build_vocab(sequences: list):
    all_tokens = sorted({tok for seq in sequences for tok in seq})
    token_to_idx = {tok: i for i, tok in enumerate(all_tokens)}
    idx_to_token = {i: tok for tok, i in token_to_idx.items()}
    return token_to_idx, idx_to_token


def write_json(name: str, data: dict):
    tmp = MODELS_DIR / (name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for attempt in range(20):  # Windows: the UI may be reading the target
        try:
            return os.replace(tmp, MODELS_DIR / name)
        except PermissionError:
            time.sleep(0.05)


def train(epochs: int = EPOCHS):
    with open(DATA_DIR / "sequences.pkl", "rb") as f:
        sequences = pickle.load(f)

    token_to_idx, idx_to_token = build_vocab(sequences)
    vocab_size = len(token_to_idx)
    print(f"Vocabulary size: {vocab_size}")

    dataset = NoteSequenceDataset(sequences, token_to_idx, SEQ_LEN)
    print(f"Training examples (sliding windows): {len(dataset)}")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = MusicLSTM(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    model.train()
    status = {"state": "running", "epochs": epochs, "losses": [], "updated": time.time(),
              "sequences": len(sequences), "vocab_size": vocab_size}
    write_json("training_status.json", status)
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_batch)
            # logits: (batch, seq_len, vocab) -> flatten to (batch*seq_len, vocab)
            loss = criterion(logits.reshape(-1, vocab_size), y_batch.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        status["losses"].append(avg_loss)
        status["updated"] = time.time()
        write_json("training_status.json", status)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} — loss: {avg_loss:.4f}", flush=True)

    # Back up the current model before replacing it.
    if (MODELS_DIR / "music_lstm.pt").exists():
        backup = MODELS_DIR / "backups" / time.strftime("%Y%m%d-%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for name in ("music_lstm.pt", "vocab.pkl", "training_history.json"):
            if (MODELS_DIR / name).exists():
                shutil.copy2(MODELS_DIR / name, backup / name)

    torch.save(model.state_dict(), MODELS_DIR / "music_lstm.pt")
    with open(MODELS_DIR / "vocab.pkl", "wb") as f:
        pickle.dump({
            "token_to_idx": token_to_idx,
            "idx_to_token": idx_to_token,
            "seq_len": SEQ_LEN,
        }, f)

    status["state"] = "completed"
    write_json("training_history.json", status)
    write_json("training_status.json", status)

    print(f"\nSaved trained model to {MODELS_DIR / 'music_lstm.pt'}")
    print(f"Saved vocabulary to {MODELS_DIR / 'vocab.pkl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    try:
        train(args.epochs)
    except Exception as e:
        write_json("training_status.json", {"state": "failed", "error": str(e), "losses": []})
        raise
