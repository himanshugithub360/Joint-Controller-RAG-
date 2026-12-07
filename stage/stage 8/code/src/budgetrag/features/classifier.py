# =================================================================================================
# Stage 8: Features and the complexity classifier
# Source: src/budgetrag/features/classifier.py (reference copy; the code that runs is the original)
# Role in this stage: Runs the Adaptive-RAG complexity classifier at inference time.
# =================================================================================================

"""Adaptive-RAG complexity classifier at run time (plan Stage 8, step 1).

The checkpoint is trained on Kaggle with Adaptive-RAG's own script (kaggle/run_stage8.sh). The
probabilities of the cached questions come from kaggle/stage8_classify.py; this class scores new
questions (e.g. live runs) the same way: input question.strip() truncated to 384 tokens, the
decoder's first-step logits for the tokens 'A', 'B', 'C', softmax over those three.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["A", "B", "C"]          # no retrieval, single-step, multi-step


class ComplexityClassifier:
    def __init__(self, model_dir: Path, device: str | None = None, batch_size: int = 100, max_seq_length: int = 384):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device).eval()
        self.ids = [self.tok(c).input_ids[0] for c in CLASSES]
        self.batch_size, self.max_len = batch_size, min(max_seq_length, self.tok.model_max_length)

    def predict_proba(self, questions: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        start = self.model.config.decoder_start_token_id
        with torch.no_grad():
            for i in range(0, len(questions), self.batch_size):
                b = self.tok([q.strip() for q in questions[i:i + self.batch_size]], truncation=True,
                             max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
                dec = torch.full((b["input_ids"].shape[0], 1), start, dtype=torch.long, device=self.device)
                logits = self.model(**b, decoder_input_ids=dec).logits[:, 0]
                out.append(torch.softmax(logits[:, self.ids].float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


def load_probs(path: Path) -> pd.DataFrame:
    """question_probs.csv from Kaggle -> qid-indexed frame with p_A, p_B, p_C."""
    return pd.read_csv(path).set_index("qid")


__all__ = ["CLASSES", "ComplexityClassifier", "load_probs"]
