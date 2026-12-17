"""Read local UCI data and make reproducible, disjoint partitions."""
from __future__ import annotations

import hashlib
import io
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = {"ham": 0, "spam": 1}


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def tokenize(text: str) -> list[str]:
    """Lightweight shared tokenizer, with no external language-model downloads."""
    text = normalize_text(text)
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    return re.findall(r"\b\w+(?:'\w+)?\b|[£$€!?]", text, flags=re.UNICODE)


def resolve_source(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(
            f"Data path does not exist: {path}\n"
            'Use --data-dir "C:\\Users\\于沈豪\\Desktop\\sms+spam+collection"'
        )
    for pattern in ("SMSSpamCollection", "SMSSpamCollection.txt", "spam.csv", "*.zip"):
        matches = sorted(p for p in path.rglob(pattern) if p.is_file())
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Multiple matching files under {path}. Pass the exact file path.")
    raise FileNotFoundError(
        f"No SMSSpamCollection, SMSSpamCollection.txt, spam.csv or ZIP found in {path}."
    )


def _decode(raw: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode data file")


def read_local_data(path: str | Path) -> tuple[pd.DataFrame, dict]:
    source = resolve_source(path)
    raw = source.read_bytes()
    content_name = source.name
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = [n for n in archive.namelist()
                       if Path(n).name in ("SMSSpamCollection", "SMSSpamCollection.txt", "spam.csv")]
            if len(members) != 1:
                raise ValueError("ZIP must contain exactly one supported SMS data file.")
            if archive.getinfo(members[0]).file_size > 20_000_000:
                raise ValueError("Unexpectedly large SMS data file in ZIP.")
            content_name = members[0]
            raw = archive.read(content_name)
    decoded, encoding = _decode(raw)
    if content_name.lower().endswith(".csv"):
        frame = pd.read_csv(io.StringIO(decoded), dtype=str, keep_default_na=False)
        columns = {c.strip().lower(): c for c in frame.columns}
        pair = next(((columns[a], columns[b]) for a, b in
                     (("label", "text"), ("label", "message"), ("v1", "v2"))
                     if a in columns and b in columns), None)
        if pair is None:
            raise ValueError("CSV needs label/text, label/message, or v1/v2 columns.")
        frame = frame.loc[:, list(pair)].copy()
        frame.columns = ["label", "text"]
    else:
        rows = []
        for line_number, line in enumerate(decoded.splitlines(), start=1):
            if not line.strip():
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                raise ValueError(f"Line {line_number} has no TAB between label and message.")
            rows.append(parts)
        frame = pd.DataFrame(rows, columns=["label", "text"])
    if frame.empty:
        raise ValueError("The data file is empty.")
    frame["label"] = frame["label"].str.strip().str.lower()
    unknown = sorted(set(frame["label"]) - set(LABELS))
    if unknown:
        raise ValueError(f"Unexpected labels: {unknown}. Expected ham/spam.")
    info = {
        "source_file": str(source.resolve()), "content_name": content_name,
        "content_sha256": hashlib.sha256(raw).hexdigest(), "encoding": encoding,
        "parsed_rows": len(frame),
    }
    return frame, info


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    data = frame.copy()
    data["canonical"] = data["text"].map(normalize_text)
    empty = int((data["canonical"] == "").sum())
    data = data.loc[data["canonical"] != ""].copy()
    conflict_keys = data.groupby("canonical")["label"].nunique()
    conflict_keys = set(conflict_keys[conflict_keys > 1].index)
    conflicts = data["canonical"].isin(conflict_keys)
    conflict_rows = int(conflicts.sum())
    data = data.loc[~conflicts].copy()
    before = len(data)
    data = data.drop_duplicates("canonical", keep="first").copy()
    duplicates = before - len(data)
    data["message_id"] = data["canonical"].map(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    data["label_id"] = data["label"].map(LABELS).astype(int)
    data = data[["message_id", "label", "label_id", "text"]].reset_index(drop=True)
    counts = data["label"].value_counts().to_dict()
    if any(counts.get(label, 0) < 20 for label in LABELS):
        raise ValueError("Need at least 20 distinct messages per class for four partitions.")
    return data, {
        "empty_rows_removed": empty, "conflicting_groups_removed": len(conflict_keys),
        "conflicting_rows_removed": conflict_rows, "duplicate_rows_removed": duplicates,
        "clean_rows": len(data), "class_counts": {k: int(v) for k, v in counts.items()},
        "deduplication": "Unicode NFKC + casefold + whitespace; conflicting groups dropped",
        "limitation": "Exact normalized duplicates are removed; near-duplicate templates may remain.",
    }


def make_splits(data: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    # Approximately 65/10/10/15%; rounding is determined by sklearn.
    remainder, test = train_test_split(data, test_size=.15, random_state=seed,
                                       stratify=data["label_id"])
    remainder, calibration = train_test_split(
        remainder, test_size=.10 / .85, random_state=seed + 1,
        stratify=remainder["label_id"])
    train, validation = train_test_split(
        remainder, test_size=.10 / .75, random_state=seed + 2,
        stratify=remainder["label_id"])
    splits = {"train": train, "validation": validation,
              "calibration": calibration, "test": test}
    seen: set[str] = set()
    for name, split in splits.items():
        ids = set(split["message_id"])
        if seen & ids:
            raise RuntimeError("Duplicate message leaked between partitions.")
        if set(split["label_id"]) != {0, 1}:
            raise ValueError(f"Partition {name} does not contain both classes.")
        seen.update(ids)
        splits[name] = split.reset_index(drop=True)
    return splits


def build_vocab(texts: list[str], max_vocab: int = 10000, min_freq: int = 2) -> dict[str, int]:
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count >= min_freq and token not in vocab and len(vocab) < max_vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_length: int) -> np.ndarray:
    encoded = np.zeros((len(texts), max_length), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = tokenize(text)[:max_length]
        ids = [vocab.get(token, 1) for token in tokens] or [1]
        encoded[i, :len(ids)] = ids
    return encoded
