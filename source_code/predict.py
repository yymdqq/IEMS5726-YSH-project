"""Command-line prediction, interactive input and CSV batch prediction."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from sms_backend.predictor import SMSPredictor
from sms_backend.reporting import save_csv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Predict using a completed SMS backend run.")
    parser.add_argument("--run-dir", type=Path, help="Default: latest completed run in project outputs.")
    parser.add_argument("--model", choices=["recommended", "baseline", "cnn"], default="recommended")
    parser.add_argument("--policy", choices=["default", "controlled"], default="controlled")
    parser.add_argument("--threshold", type=float, help="Optional custom threshold in [0,1].")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="One English SMS message.")
    mode.add_argument("--interactive", action="store_true", help="Repeated interactive input; /quit exits.")
    mode.add_argument("--csv", type=Path, help="CSV with text, message or v2 column.")
    parser.add_argument("--text-column", help="Override input CSV text column name.")
    parser.add_argument("--output", type=Path, default=ROOT / "predictions.csv")
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0,1].")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        run = args.run_dir
        if run is None:
            pointer = ROOT / "outputs" / "latest.json"
            if not pointer.is_file():
                raise FileNotFoundError("No completed run found. Train first, or pass --run-dir.")
            run = pointer.parent / json.loads(pointer.read_text(encoding="utf-8"))["run_name"]
        predictor = SMSPredictor(run, model=args.model, policy=args.policy)
        print(f"Model={predictor.model_name} | policy={args.policy} | "
              f"threshold={predictor.threshold if args.threshold is None else args.threshold:.6f}")
        print("spam_score is an uncalibrated model score, not a guaranteed probability.")
        if args.text is not None:
            print(json.dumps(predictor.predict_one(args.text, args.threshold), ensure_ascii=False, indent=2))
        elif args.interactive:
            print("Enter an English SMS. Type /quit to exit.")
            while True:
                try:
                    text = input("SMS> ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if text.strip().lower() == "/quit":
                    break
                if not text.strip():
                    continue
                print(json.dumps(predictor.predict_one(text, args.threshold), ensure_ascii=False, indent=2))
        else:
            frame = pd.read_csv(args.csv, keep_default_na=False, dtype=str, encoding="utf-8-sig")
            column = args.text_column or next((c for c in ("text", "message", "v2") if c in frame), None)
            if column is None or column not in frame:
                raise ValueError("CSV needs a text/message/v2 column, or specify --text-column.")
            result = predictor.predict_batch(frame[column].tolist(), args.threshold)
            output = frame.copy()
            for key in ("predicted_label", "spam_score", "threshold", "model", "policy"):
                output[key] = [row[key] for row in result]
            save_csv(output, args.output)
            print(f"Wrote {len(output)} predictions to {args.output.resolve()}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
