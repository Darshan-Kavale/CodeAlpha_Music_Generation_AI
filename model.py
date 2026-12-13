"""
Step 3: Deep learning model — a stacked LSTM that learns to predict the
next note/duration token given a window of preceding tokens.

This is a standard next-token language model, applied to music instead of
text: the "vocabulary" is note+duration events instead of words.
"""

import torch
import torch.nn as nn


class MusicLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        """
        x: (batch, seq_len) token indices
        Returns logits over the vocabulary for the NEXT token after each
        position, plus the final hidden state (used for step-by-step
        generation so we don't have to replay the whole sequence each time).
        """
        embedded = self.embedding(x)                 # (batch, seq_len, embed_dim)
        lstm_out, hidden = self.lstm(embedded, hidden)  # (batch, seq_len, hidden_dim)
        lstm_out = self.dropout(lstm_out)
        logits = self.fc(lstm_out)                    # (batch, seq_len, vocab_size)
        return logits, hidden
