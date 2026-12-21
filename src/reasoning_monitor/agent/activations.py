"""Real activation capture from a HuggingFace causal LM.

The extractor mean-pools a chosen hidden layer over each reasoning step. Model
calls use local inference mode and never change process-wide gradient state.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@lru_cache(maxsize=2)
def _load(model_name: str):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
    model.eval()
    return tok, model


class ActivationExtractor:
    """Extract a fixed-size activation vector for a piece of reasoning text."""

    def __init__(self, model_name: str = "gpt2", layer: int = -1):
        self.model_name = model_name
        self.layer = layer

    def vector(self, text: str) -> "np.ndarray":
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        import torch

        tok, model = _load(self.model_name)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
        with torch.inference_mode():
            out = model(**enc)
            # hidden_states: tuple(num_layers+1) of [batch, seq, hidden]
            hs = out.hidden_states[self.layer][0]          # [seq, hidden]
            mask = enc["attention_mask"][0].unsqueeze(-1)  # [seq, 1]
            pooled = (hs * mask).sum(0) / mask.sum().clamp(min=1)
        return pooled.detach().cpu().numpy().astype("float32")

    def batch(self, texts: list[str]) -> "np.ndarray":
        if not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError("texts must be a non-empty sequence")

        import numpy as np

        return np.stack([self.vector(text) for text in texts])
