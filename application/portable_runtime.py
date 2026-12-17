"""Exact TF-IDF inference and NumPy TextCNN inference for native / browser Python.

No keyword rules, network requests or training are performed here.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np


def tokenize(text: str) -> list[str]:
    text = " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    return re.findall(r"\b\w+(?:'\w+)?\b|[£$€!?]", text, flags=re.UNICODE)


def sigmoid(value):
    value = np.asarray(value, dtype=np.float64)
    return 1. / (1. + np.exp(-np.clip(value, -709, 709)))


class PortableModel:
    def __init__(self, directory: str | Path, model: str):
        self.directory = Path(directory)
        self.name = model
        if model == "baseline":
            bundle = json.loads((self.directory / "baseline.json").read_text(encoding="utf-8"))
            self.vocabulary = bundle["vocabulary"]
            self.idf = np.asarray(bundle["idf"], dtype=np.float64)
            self.coefficients = np.asarray(bundle["coefficients"], dtype=np.float64)
            self.intercept = float(bundle["intercept"])
        elif model == "cnn":
            config = json.loads((self.directory / "cnn.json").read_text(encoding="utf-8"))
            self.vocabulary = config["vocabulary"]
            self.max_length = int(config["max_length"])
            with np.load(self.directory / "cnn_weights.npz", allow_pickle=False) as weights:
                self.weights = {key: weights[key] for key in weights.files}
        else:
            raise ValueError("Unknown model")

    def _tfidf(self, text):
        tokens = tokenize(text)
        terms = tokens + [" ".join(tokens[i:i + 2]) for i in range(len(tokens) - 1)]
        counts = Counter(term for term in terms if term in self.vocabulary)
        features = [(term, self.vocabulary[term], (1 + math.log(count)) * self.idf[self.vocabulary[term]])
                    for term, count in counts.items()]
        norm = math.sqrt(sum(value * value for _, _, value in features)) or 1.
        return [(term, index, value / norm) for term, index, value in features]

    def explain(self, text):
        if self.name != "baseline":
            return []
        rows = [{"term": term, "contribution": float(value * self.coefficients[index])}
                for term, index, value in self._tfidf(text)]
        return sorted(rows, key=lambda row: abs(row["contribution"]), reverse=True)[:12]

    def score_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty(0, float)
        if self.name == "baseline":
            return np.asarray([float(sigmoid(self.intercept + sum(
                value * self.coefficients[index] for _, index, value in self._tfidf(text))))
                for text in texts])
        outputs = []
        # Small chunks keep browser-memory use bounded.
        for start in range(0, len(texts), 8):
            block = texts[start:start + 8]
            ids = np.zeros((len(block), self.max_length), dtype=np.int64)
            for row, text in enumerate(block):
                words = tokenize(text)[:self.max_length]
                values = [self.vocabulary.get(word, 1) for word in words] or [1]
                ids[row, :len(values)] = values
            embedded = self.weights["embedding.weight"][ids]
            pooled = []
            for i, kernel in enumerate((3, 4, 5)):
                windows = np.lib.stride_tricks.sliding_window_view(embedded, kernel, axis=1)
                result = np.einsum("blek,cek->blc", windows, self.weights[f"convs.{i}.weight"], optimize=True)
                result += self.weights[f"convs.{i}.bias"][None, None, :]
                pooled.append(np.maximum(result, 0).max(axis=1))
            features = np.concatenate(pooled, axis=1)
            logits = features @ self.weights["output.weight"].T + self.weights["output.bias"]
            outputs.append(sigmoid(logits.reshape(-1)))
        return np.concatenate(outputs)
