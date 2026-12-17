"""Train an offline SMS classifier. Run this file from Windows PowerShell."""
from __future__ import annotations

import argparse
import importlib.metadata
import logging
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tqdm.auto import tqdm

from sms_backend.data import (build_vocab, clean_data, encode_texts, make_splits,
                              normalize_text, read_local_data, tokenize)
from sms_backend.metrics import measure, select_threshold
from sms_backend.reporting import (data_plots, evaluate_test, history_plot, save_csv,
                                   threshold_plot, write_json)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = str(ROOT / "SMSSpamCollection")


def parse_args():
    parser = argparse.ArgumentParser(description="Train SMS baseline and TextCNN with live progress.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA,
                        help="Folder, SMSSpamCollection file, ZIP, or supported CSV.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--run-name", help="Optional new folder name; existing folders are never reused.")
    parser.add_argument("--models", choices=["both", "baseline", "cnn"], default="both")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--target-fpr", type=float, default=.01,
                        help="Empirical ham FPR limit on threshold-selection data, e.g. 0.01 = 1%%.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-vocab", type=int, default=10000)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=.5)
    args = parser.parse_args()
    positive = [args.epochs, args.batch_size, args.learning_rate, args.patience,
                args.threads, args.embedding_dim, args.channels]
    if any(x <= 0 for x in positive) or args.max_length < 5 or args.max_vocab < 10:
        parser.error("Counts and learning rate must be positive; max-length >= 5; max-vocab >= 10.")
    if not 0 <= args.target_fpr <= 1 or not 0 <= args.dropout < 1:
        parser.error("target-fpr must be in [0,1]; dropout in [0,1).")
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in (".", "..")):
        parser.error("run-name must be a simple folder name.")
    return args


def setup_logging(run: Path):
    logger = logging.getLogger("sms_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(run / "training.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def train_baseline(splits, run, logger, seed):
    started = time.perf_counter()
    model_dir = run / "models" / "baseline"
    model_dir.mkdir(parents=True)
    vectorizer = TfidfVectorizer(preprocessor=normalize_text, tokenizer=tokenize,
                                 token_pattern=None, lowercase=False, ngram_range=(1, 2),
                                 min_df=2, max_features=30000, sublinear_tf=True)
    classifier = LogisticRegression(C=4., class_weight="balanced", solver="liblinear",
                                    max_iter=1500, random_state=seed)
    logger.info("[BASELINE] Fitting TF-IDF on TRAIN only ...")
    with tqdm(total=3, desc="TF-IDF + LogisticRegression", unit="stage", dynamic_ncols=True) as bar:
        x_train = vectorizer.fit_transform(splits["train"]["text"])
        bar.update()
        logger.info("[BASELINE] Training classifier (%s features) ...", x_train.shape[1])
        classifier.fit(x_train, splits["train"]["label_id"])
        bar.update()
        val_scores = classifier.predict_proba(vectorizer.transform(splits["validation"]["text"]))[:, 1]
        joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, model_dir / "model.joblib")
        bar.update()
    terms = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    order = np.r_[np.argsort(weights)[:30], np.argsort(weights)[-30:][::-1]]
    save_csv(pd.DataFrame({"term": terms[order], "coefficient": weights[order]}),
             run / "reports" / "baseline_top_terms.csv")
    metrics = measure(splits["validation"]["label_id"], val_scores, .5)
    logger.info("[BASELINE] Validation AP=%.4f | spam F1=%.4f | training %.2fs",
                metrics["average_precision"], metrics["spam_f1"], time.perf_counter() - started)
    return {"type": "baseline", "artifact": "models/baseline/model.joblib",
            "validation_metrics": metrics, "training_seconds": time.perf_counter() - started}


def train_cnn(splits, run, logger, args):
    try:
        import torch
        from sms_backend.cnn import TextCNN, make_loader, score_loader
    except ImportError as exc:
        raise RuntimeError("PyTorch missing. Install requirements, or use --models baseline.") from exc
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu or auto.")
    logger.info("[CNN] Device=%s | CPU threads=%d | batch size=%d", device, args.threads, args.batch_size)
    train = splits["train"]
    vocab = build_vocab(train["text"].tolist(), args.max_vocab)
    model_dir = run / "models" / "cnn"
    model_dir.mkdir(parents=True)
    write_json(model_dir / "vocabulary.json", vocab)
    loaders = {}
    for name in ("train", "validation"):
        encoded = encode_texts(splits[name]["text"].tolist(), vocab, args.max_length)
        loaders[name] = make_loader(encoded, splits[name]["label_id"].to_numpy(),
                                    args.batch_size, shuffle=(name == "train"), seed=args.seed)
    config = {"vocab_size": len(vocab), "embedding_dim": args.embedding_dim,
              "channels": args.channels, "dropout": args.dropout}
    model = TextCNN(**config).to(device)
    ratio = float((train["label_id"] == 0).sum() / (train["label_id"] == 1).sum())
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.0001)
    logger.info("[CNN] Vocabulary=%d | Parameters=%d | max-length=%d | positive class weight=%.3f",
                len(vocab), sum(p.numel() for p in model.parameters()), args.max_length, ratio)
    best_ap, best_loss, best_epoch, stale, history = -1., float("inf"), 0, 0, []
    best_path = model_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum, correct, samples = 0., 0, 0
        progress = tqdm(loaders["train"], desc=f"TextCNN epoch {epoch}/{args.epochs}",
                        unit="batch", dynamic_ncols=True)
        for inputs, labels in progress:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            count = len(labels)
            loss_sum += float(loss.item()) * count
            correct += int(((logits.detach() > 0) == (labels == 1)).sum().item())
            samples += count
            progress.set_postfix(loss=f"{loss_sum / samples:.4f}",
                                 acc=f"{correct / samples:.3f}", refresh=True)
        scores, val_loss = score_loader(model, loaders["validation"], device, criterion,
                                        description=f"Validation {epoch}/{args.epochs}")
        metrics = measure(splits["validation"]["label_id"], scores, .5)
        record = {"epoch": epoch, "train_loss": loss_sum / samples,
                  "train_accuracy": correct / samples, "validation_loss": val_loss,
                  "validation_accuracy": metrics["accuracy"],
                  "validation_ap": metrics["average_precision"],
                  "validation_spam_f1": metrics["spam_f1"],
                  "validation_spam_recall": metrics["spam_recall"],
                  "validation_ham_fpr": metrics["ham_false_positive_rate"],
                  "seconds": time.perf_counter() - epoch_started}
        history.append(record)
        save_csv(pd.DataFrame(history), run / "reports" / "cnn_history.csv")
        improvement = metrics["average_precision"] > best_ap + 1e-8 or (
            abs(metrics["average_precision"] - best_ap) <= 1e-8 and val_loss < best_loss)
        if improvement:
            best_ap, best_loss, best_epoch, stale = metrics["average_precision"], val_loss, epoch, 0
            temporary = best_path.with_suffix(".tmp")
            torch.save({"model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "model_config": config, "max_length": args.max_length,
                        "epoch": epoch, "validation_metrics": metrics}, temporary)
            temporary.replace(best_path)
        else:
            stale += 1
        logger.info("[CNN] Epoch %02d/%02d | loss=%.4f | val_loss=%.4f | val_AP=%.4f | "
                    "val_F1=%.4f | val_recall=%.4f | val_ham_FPR=%.4f | %.1fs%s",
                    epoch, args.epochs, record["train_loss"], val_loss, best_ap if improvement else metrics["average_precision"],
                    metrics["spam_f1"], metrics["spam_recall"], metrics["ham_false_positive_rate"],
                    record["seconds"], " | best checkpoint saved" if improvement else "")
        if stale >= args.patience:
            logger.info("[CNN] Early stopping: no validation AP improvement for %d epochs.", args.patience)
            break
    history_plot(pd.DataFrame(history), run / "reports" / "cnn_learning_curves.png")
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    logger.info("[CNN] Best epoch=%d | validation AP=%.4f", best_epoch, best_ap)
    return {"type": "cnn", "artifact": "models/cnn/best.pt",
            "vocabulary": "models/cnn/vocabulary.json", "device_used": device,
            "validation_metrics": checkpoint["validation_metrics"],
            "best_epoch": best_epoch, "epochs_completed": len(history),
            "training_seconds": time.perf_counter() - started}


def main():
    args = parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or (datetime.now().strftime("run_%Y%m%d_%H%M%S") + f"_{os.getpid()}")
    run = args.output_dir / run_name
    run.mkdir(exist_ok=False)
    for folder in ("data", "models", "reports"):
        (run / folder).mkdir()
    logger = setup_logging(run)
    started = time.perf_counter()
    write_json(run / "status.json", {"status": "running"})
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        logger.info("SMS backend | Python %s | run=%s", platform.python_version(), run)
        settings = {key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}
        versions = {package: importlib.metadata.version(package) for package in
                    ["numpy", "pandas", "scikit-learn", "joblib", "matplotlib", "tqdm"]}
        try:
            versions["torch"] = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            versions["torch"] = "not installed"
        write_json(run / "config.json", {"settings": settings, "versions": versions,
                                         "python": sys.version, "platform": platform.platform()})
        logger.info("[1/6] Reading local data: %s", args.data_dir)
        raw, source_info = read_local_data(args.data_dir)
        data, quality = clean_data(raw)
        splits = make_splits(data, args.seed)
        write_json(run / "reports" / "data_quality.json", {**source_info, **quality,
                   "no_normalized_duplicates_across_partitions": True,
                   "partitions": {name: {"rows": len(part), "ham": int((part.label_id == 0).sum()),
                                         "spam": int((part.label_id == 1).sum())}
                                  for name, part in splits.items()}})
        logger.info("Parsed=%d | clean=%d | removed duplicates=%d | conflicting rows=%d",
                    len(raw), len(data), quality["duplicate_rows_removed"], quality["conflicting_rows_removed"])
        for name, part in splits.items():
            logger.info("%-12s n=%d | ham=%d | spam=%d", name, len(part),
                        (part.label_id == 0).sum(), (part.label_id == 1).sum())
            save_csv(part, run / "data" / f"{name}.csv")
        data_plots(splits, run / "reports")
        logger.info("[2/6] Training models; TEST is not used for fitting or model selection.")
        models = {}
        if args.models in ("both", "baseline"):
            models["baseline"] = train_baseline(splits, run, logger, args.seed)
        if args.models in ("both", "cnn"):
            models["cnn"] = train_cnn(splits, run, logger, args)
        selected = max(models, key=lambda key: models[key]["validation_metrics"]["average_precision"])
        manifest = {"schema_version": 1, "models": models, "recommended_model": selected,
                    "model_selection": "Highest validation average precision; test scores never used.",
                    "score_semantics": "Uncalibrated score in [0,1]; spam iff score > threshold.",
                    "labels": {"0": "ham", "1": "spam"}, "settings": settings}
        # Temporary manifest is sufficient for the shared inference implementation.
        write_json(run / "manifest.json", manifest)
        from sms_backend.predictor import SMSPredictor
        logger.info("[3/6] Selecting thresholds on independent CALIBRATION data (target ham FPR %.2f%%).",
                    args.target_fpr * 100)
        predictors = {}
        for name, description in models.items():
            predictor = SMSPredictor(run, model=name, policy="default", threads=args.threads)
            scores = predictor.score_texts(splits["calibration"]["text"].tolist())
            threshold, curve, details = select_threshold(
                splits["calibration"]["label_id"], scores, args.target_fpr)
            description["controlled_threshold"] = threshold
            description["threshold_selection"] = details
            save_csv(curve, run / "reports" / f"{name}_calibration_threshold_curve.csv")
            write_json(run / "reports" / f"{name}_threshold_selection.json", details)
            threshold_plot(curve, threshold, args.target_fpr,
                           run / "reports" / f"{name}_threshold_tradeoff.png")
            predictors[name] = predictor
            logger.info("[%s] Controlled threshold=%.6f | calibration ham FPR=%.3f%% | spam recall=%.3f%%",
                        name.upper(), threshold,
                        details["calibration_controlled_metrics"]["ham_false_positive_rate"] * 100,
                        details["calibration_controlled_metrics"]["spam_recall"] * 100)
        manifest["models"] = models
        write_json(run / "manifest.json", manifest)
        logger.info("[4/6] Models and thresholds are locked. Evaluating TEST now.")
        summary = []
        for name, predictor in predictors.items():
            scores = predictor.score_texts(splits["test"]["text"].tolist())
            rows = evaluate_test(name, splits["test"], scores,
                                 models[name]["controlled_threshold"], run / "reports")
            summary.extend(rows)
            for row in rows:
                logger.info("TEST %-8s %-10s | acc=%.4f | spam_P=%.4f | spam_R=%.4f | F1=%.4f | "
                            "ham_FPR=%.4f | FP=%d | FN=%d", name, row["policy"], row["accuracy"],
                            row["spam_precision"], row["spam_recall"], row["spam_f1"],
                            row["ham_false_positive_rate"], row["fp"], row["fn"])
        save_csv(pd.DataFrame(summary), run / "reports" / "summary.csv")
        write_json(run / "reports" / "summary.json", summary)
        logger.info("[5/6] Reports and prediction CSVs saved: %s", run / "reports")
        elapsed = time.perf_counter() - started
        write_json(run / "status.json", {"status": "completed", "total_seconds": elapsed,
                                         "recommended_model": selected})
        write_json(args.output_dir / "latest.json", {"run_name": run.name})
        logger.info("[6/6] COMPLETED in %.1fs | recommended by VALIDATION: %s", elapsed, selected)
        logger.info("Empirical FPR target is NOT a guarantee for test or future messages.")
        logger.info('Predict: python source_code/predict.py --run-dir "%s" --interactive', run)
        return 0
    except KeyboardInterrupt:
        write_json(run / "status.json", {"status": "interrupted"})
        logger.warning("Interrupted. Existing checkpoints/history are retained. Rerun to create a fresh run.")
        return 130
    except Exception:
        write_json(run / "status.json", {"status": "failed"})
        logger.exception("Training failed. See error above and training.log.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
