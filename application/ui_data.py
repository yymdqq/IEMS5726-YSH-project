"""Read existing run artifacts; keep their provenance visible in the UI."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def discover_run(project_root: Path):
    explicit = os.environ.get("SMS_RUN_DIR")
    if explicit:
        run = Path(explicit).expanduser().resolve()
        if not (run / "manifest.json").is_file():
            raise FileNotFoundError(f"SMS_RUN_DIR does not contain manifest.json: {run}")
        return run
    # The full ZIP can be extracted inside the user's existing backend folder.
    # Prefer this app's own output, then its immediate parent's completed run.
    for base in (project_root, project_root.parent):
        pointer = base / "outputs" / "latest.json"
        if pointer.is_file():
            run = pointer.parent / json_read(pointer)["run_name"]
            if ((run / "manifest.json").is_file()
                    and (run / "status.json").is_file()
                    and json_read(run / "status.json")["status"] == "completed"):
                return run.resolve()
    return None


def dashboard_from_run(run: Path, source_kind="local"):
    manifest = json_read(run / "manifest.json")
    reports = run / "reports"
    quality = json_read(reports / "data_quality.json")
    config = json_read(run / "config.json")
    training = pd.read_csv(run / "data" / "train.csv", keep_default_na=False)
    hist = []
    for label in ("ham", "spam"):
        lengths = training.loc[training.label == label, "text"].str.len().to_numpy()
        edges = np.arange(0, 1101, 50)
        counts, _ = np.histogram(np.minimum(lengths, 1099), bins=edges)
        hist.extend({"length": int(edges[i]), "count": int(count), "label": label}
                    for i, count in enumerate(counts))
    payload = {
        "schema_version": 1,
        "source": {"kind": source_kind, "run_id": run.name,
                   "description": "Local completed training run" if source_kind == "local" else "Bundled demonstration model - UCI reproduction",
                   "note": "Loaded from actual local training outputs." if source_kind == "local" else
                           "Trained on UCI data in the development environment; these are not the Windows model files.",
                   "python": config.get("python", "").split()[0],
                   "source_sha256": quality.get("content_sha256"),
                   "versions": config.get("versions", {})},
        "quality": quality, "models": manifest["models"],
        "recommended_model": manifest["recommended_model"],
        "summary": pd.read_csv(reports / "summary.csv").to_dict("records"),
        "length_histogram": hist, "test": {}, "calibration": {},
        "history": pd.read_csv(reports / "cnn_history.csv").to_dict("records")
                   if (reports / "cnn_history.csv").is_file() else [],
    }
    # Only model/threshold selection partition is used by the interactive threshold lab.
    from sms_backend.predictor import SMSPredictor
    calibration = pd.read_csv(run / "data" / "calibration.csv", keep_default_na=False)
    for name in manifest["models"]:
        predictions = pd.read_csv(reports / f"{name}_default_test_predictions.csv", keep_default_na=False)
        payload["test"][name] = predictions[["message_id", "text", "label_id", "label", "spam_score"]].to_dict("records")
        scores = SMSPredictor(run, model=name).score_texts(calibration.text.tolist())
        payload["calibration"][name] = {"labels": calibration.label_id.tolist(), "scores": scores.tolist()}
    return payload


class LocalModel:
    def __init__(self, run, model):
        from sms_backend.predictor import SMSPredictor
        self.backend = SMSPredictor(run, model=model)
        self.name = model

    def score_texts(self, texts):
        return self.backend.score_texts(texts)

    def explain(self, text):
        if self.name != "baseline":
            return []
        vector = self.backend.vectorizer.transform([text])
        terms = self.backend.vectorizer.get_feature_names_out()
        coefficients = self.backend.classifier.coef_[0]
        rows = [{"term": str(terms[i]), "contribution": float(v * coefficients[i])}
                for i, v in zip(vector.indices, vector.data)]
        return sorted(rows, key=lambda row: abs(row["contribution"]), reverse=True)[:12]


def operating_point(labels, scores, threshold):
    labels = np.asarray(labels, dtype=int)
    predicted = np.asarray(scores) > float(threshold)
    tp = int(((labels == 1) & predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn) if tp + fn else 0.
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / len(labels), "spam_precision": precision,
            "spam_recall": recall, "ham_false_positive_rate": fp / (fp + tn),
            "spam_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.}
