"""Reusable inference API for the later Streamlit frontend."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .data import encode_texts
from .metrics import classify


class SMSPredictor:
    def __init__(self, run_dir: str | Path, model: str = "recommended",
                 policy: str = "controlled", threads: int = 4):
        self.run_dir = Path(run_dir).resolve()
        manifest_path = self.run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No manifest.json found in {self.run_dir}. Train a model first.")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.model_name = self.manifest["recommended_model"] if model == "recommended" else model
        if self.model_name not in self.manifest["models"]:
            raise ValueError(f"Model {self.model_name!r} was not trained in this run.")
        if policy not in ("default", "controlled"):
            raise ValueError("policy must be default or controlled.")
        self.policy = policy
        description = self.manifest["models"][self.model_name]
        self.threshold = .5 if policy == "default" else description.get("controlled_threshold")
        if self.threshold is None:
            raise ValueError("Threshold selection has not finished; use a completed run.")
        if self.model_name == "baseline":
            bundle = joblib.load(self.run_dir / description["artifact"])
            self.vectorizer, self.classifier = bundle["vectorizer"], bundle["classifier"]
        else:
            import torch
            from .cnn import TextCNN
            torch.set_num_threads(threads)
            checkpoint = torch.load(self.run_dir / description["artifact"],
                                    map_location="cpu", weights_only=True)
            self.model = TextCNN(**checkpoint["model_config"])
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            self.max_length = checkpoint["max_length"]
            self.vocab = json.loads((self.run_dir / description["vocabulary"]).read_text(encoding="utf-8"))

    def score_texts(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        if not isinstance(texts, list) or any(not isinstance(t, str) for t in texts):
            raise ValueError("texts must be a list of strings.")
        if any(not text.strip() for text in texts):
            raise ValueError("Empty messages are not supported.")
        if not texts:
            return np.empty(0, dtype=float)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.model_name == "baseline":
            return self.classifier.predict_proba(self.vectorizer.transform(texts))[:, 1]
        import torch
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = encode_texts(texts[start:start + batch_size], self.vocab, self.max_length)
                logits = self.model(torch.as_tensor(encoded, dtype=torch.long))
                scores.append(torch.sigmoid(logits).numpy())
        return np.concatenate(scores)

    def predict_batch(self, texts: list[str], threshold: float | None = None) -> list[dict]:
        cutoff = self.threshold if threshold is None else float(threshold)
        if not 0 <= cutoff <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        scores = self.score_texts(texts)
        predicted = classify(scores, cutoff)
        return [{"text": text, "predicted_label": "spam" if label else "ham",
                 "spam_score": float(score), "threshold": float(cutoff),
                 "model": self.model_name, "policy": self.policy if threshold is None else "custom"}
                for text, score, label in zip(texts, scores, predicted)]

    def predict_one(self, text: str, threshold: float | None = None) -> dict:
        return self.predict_batch([text], threshold=threshold)[0]
