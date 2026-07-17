"""Real activation capture from a HuggingFace causal LM.

This turns 'activation capture is just an interface' into a concrete runtime:
we run a small local model (default gpt2) over each reasoning step's text and
capture the mean-pooled hidden state of a chosen layer. No API key; CPU is fine.

The vectors this produces are what ActivationProbe trains on.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import numpy as np


@lru_cache(maxsize=2)
def _load(model_name: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.eval()
    torch.set_grad_enabled(False)
    return tok, model


class ActivationExtractor:
    """Extracts a fixed-size activation vector for a piece of reasoning text."""

    def __init__(self, model_name: str = "gpt2", layer: int = -1):
        self.model_name = model_name
        self.layer = layer

    def vector(self, text: str) -> np.ndarray:
        import torch

        tok, model = _load(self.model_name)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
        out = model(**enc)
        # hidden_states: tuple(num_layers+1) of [batch, seq, hidden]
        hs = out.hidden_states[self.layer][0]          # [seq, hidden]
        mask = enc["attention_mask"][0].unsqueeze(-1)  # [seq, 1]
        pooled = (hs * mask).sum(0) / mask.sum().clamp(min=1)
        return pooled.detach().cpu().numpy().astype("float32")

    def batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.vector(t) for t in texts])
