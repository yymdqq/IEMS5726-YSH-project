"""Export fitted models for the browser without refitting or changing test results."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application"))
from ui_data import dashboard_from_run


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "application" / "assets")
    parser.add_argument("--source-kind", choices=["local", "demo"], default="local")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if "baseline" in manifest["models"]:
        fitted = joblib.load(run / manifest["models"]["baseline"]["artifact"])
        vectorizer, classifier = fitted["vectorizer"], fitted["classifier"]
        save_json(output / "baseline.json", {"vocabulary": {key: int(value) for key, value in vectorizer.vocabulary_.items()},
                   "idf": vectorizer.idf_.tolist(), "coefficients": classifier.coef_[0].tolist(),
                   "intercept": float(classifier.intercept_[0])})
    if "cnn" in manifest["models"]:
        import torch
        description = manifest["models"]["cnn"]
        checkpoint = torch.load(run / description["artifact"], map_location="cpu", weights_only=True)
        save_json(output / "cnn.json", {"vocabulary": json.loads((run / description["vocabulary"]).read_text(encoding="utf-8")),
                                         "max_length": checkpoint["max_length"]})
        np.savez_compressed(output / "cnn_weights.npz", **{name: value.numpy() for name, value in checkpoint["model_state"].items()})
    save_json(output / "dashboard.json", dashboard_from_run(run, args.source_kind))
    print(f"Exported fitted models and real evaluation records to {output}")


if __name__ == "__main__":
    main()
