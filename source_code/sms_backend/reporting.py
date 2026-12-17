"""Save auditable CSVs and English-labelled plots, without a frontend."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .metrics import classify, measure


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def save_csv(frame: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def data_plots(splits: dict[str, pd.DataFrame], destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = pd.DataFrame({name: part["label"].value_counts()
                           for name, part in splits.items()}).fillna(0).T
    counts[["ham", "spam"]].plot.bar(ax=axes[0], rot=15, color=["#268b8d", "#df7555"])
    axes[0].set(title="Class distribution by partition", ylabel="Messages")
    train = splits["train"]
    for label, color in (("ham", "#268b8d"), ("spam", "#df7555")):
        lengths = train.loc[train["label"] == label, "text"].str.len()
        axes[1].hist(lengths, bins=40, alpha=.6, label=label, color=color)
    axes[1].set(title="Training message lengths", xlabel="Characters", ylabel="Messages")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(destination / "data_overview.png", dpi=160)
    plt.close(fig)


def history_plot(history: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for name in ("train_loss", "validation_loss"):
        axes[0].plot(history["epoch"], history[name], label=name)
    axes[0].set(title="TextCNN loss", xlabel="Epoch", ylabel="Weighted BCE")
    axes[1].plot(history["epoch"], history["validation_ap"], label="Validation AP")
    axes[1].plot(history["epoch"], history["validation_spam_f1"], label="Spam F1 at 0.5")
    axes[1].set(title="Validation performance", xlabel="Epoch", ylim=(0, 1.02))
    axes[2].plot(history["epoch"], history["train_accuracy"], label="Train (online)")
    axes[2].plot(history["epoch"], history["validation_accuracy"], label="Validation")
    axes[2].set(title="Accuracy at threshold 0.5", xlabel="Epoch", ylim=(0, 1.02))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def threshold_plot(curve: pd.DataFrame, threshold: float, target_fpr: float, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(curve["threshold"], curve["spam_recall"], label="Spam recall")
    axes[0].plot(curve["threshold"], curve["spam_precision"], label="Spam precision")
    axes[0].axvline(threshold, color="black", linestyle="--", label="Selected threshold")
    axes[0].set(xlabel="Threshold", ylabel="Metric", ylim=(0, 1.02),
                title="Threshold-selection partition")
    axes[1].plot(curve["threshold"], curve["ham_false_positive_rate"], label="Ham FPR")
    axes[1].axhline(target_fpr, color="#df7555", linestyle=":", label="Empirical FPR target")
    axes[1].axvline(threshold, color="black", linestyle="--")
    axes[1].set(xlabel="Threshold", ylabel="Ham false-positive rate", ylim=(-.005, 1.02))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_test(name: str, test: pd.DataFrame, scores, threshold: float,
                  destination: Path) -> list[dict]:
    y = test["label_id"].to_numpy()
    rows = []
    for policy, cutoff in (("default", .5), ("controlled", threshold)):
        metrics = measure(y, scores, cutoff)
        rows.append({"model": name, "policy": policy, **metrics})
        predictions = test.copy()
        predictions["spam_score"] = scores
        predictions["threshold"] = cutoff
        predicted = classify(scores, cutoff)
        predictions["predicted_label"] = np.where(predicted == 1, "spam", "ham")
        predictions["outcome"] = np.select(
            [(y == 0) & (predicted == 1), (y == 1) & (predicted == 0),
             (y == 1) & (predicted == 1)], ["FP", "FN", "TP"], default="TN")
        save_csv(predictions, destination / f"{name}_{policy}_test_predictions.csv")
        save_csv(predictions.loc[predictions["outcome"].isin(["FP", "FN"])],
                 destination / f"{name}_{policy}_errors.csv")
        matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        fig, ax = plt.subplots(figsize=(4.8, 4.3))
        ax.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                ax.text(column, row, str(matrix[row, column]), ha="center", va="center",
                        color="white" if matrix[row, column] > matrix.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["ham", "spam"],
               yticklabels=["ham", "spam"], xlabel="Predicted", ylabel="True",
               title=f"{name} / {policy} / test")
        fig.tight_layout()
        fig.savefig(destination / f"{name}_{policy}_confusion.png", dpi=160)
        plt.close(fig)
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(recall, precision)
    ax.set(xlabel="Spam recall", ylabel="Spam precision", ylim=(0, 1.02),
           title=f"{name} test precision-recall curve")
    fig.tight_layout()
    fig.savefig(destination / f"{name}_test_pr_curve.png", dpi=160)
    plt.close(fig)
    return rows
