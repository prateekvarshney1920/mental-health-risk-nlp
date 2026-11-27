"""Inference wrapper for a fine-tuned checkpoint written by src/bert_train.py.

It exposes the same small interface the rest of the project uses for the baseline
(``classes_``, ``decision_function``, ``predict``), so a trained transformer can later
be calibrated for the risk layer (src/risk.py) and explained with LIME / SHAP
(src/xai.py) without changing those modules' logic. ``decision_function`` returns raw
logits; like the LinearSVC scores, they are not calibrated probabilities.

Not wired into the dashboard yet: that waits for a full training run (EXP-040).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from src.preprocess import normalize_text


class BertTextClassifier:
    def __init__(self, checkpoint_dir: str | Path, device: str | None = None, max_length: int = 256,
                 batch_size: int = 32):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from src.bert_train import CLASSES, pick_device

        self.device = pick_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(self.device)
        self.model.eval()
        labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if labels != CLASSES:
            raise ValueError(f"Checkpoint label order {labels} differs from {CLASSES}.")
        self.classes_ = np.array(labels)
        self.max_length = max_length
        self.batch_size = batch_size

    def decision_function(self, texts: Sequence[str]) -> np.ndarray:
        from src.bert_train import predict_logits

        cleaned = [normalize_text(t) for t in texts]
        return predict_logits(self.model, self.tokenizer, cleaned, self.max_length, self.batch_size, self.device)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Softmax of the logits. Uncalibrated: calibrate before using as a risk input."""
        z = self.decision_function(texts)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.classes_[self.decision_function(texts).argmax(axis=1)]
