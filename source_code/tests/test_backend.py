"""Meaningful regression checks: leakage, tied thresholds, and persisted predictions."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source_code"))
from sms_backend.data import (build_vocab, clean_data, encode_texts, make_splits,
                              read_local_data, tokenize)
from sms_backend.metrics import classify, measure, select_threshold
from sms_backend.predictor import SMSPredictor


class BackendTests(unittest.TestCase):
    def test_dedup_conflicts_and_split_leakage(self):
        rows = [{"label": "ham" if i % 2 == 0 else "spam", "text": f"message number {i}"}
                for i in range(160)]
        rows += [{"label": "ham", "text": "  MESSAGE   NUMBER 0  "},
                 {"label": "ham", "text": "contradiction"},
                 {"label": "spam", "text": "CONTRADICTION"},
                 {"label": "ham", "text": "   "}]
        clean, info = clean_data(pd.DataFrame(rows))
        self.assertEqual(len(clean), 160)
        self.assertEqual(info["duplicate_rows_removed"], 1)
        self.assertEqual(info["conflicting_rows_removed"], 2)
        splits = make_splits(clean, 42)
        again = make_splits(clean, 42)
        seen = set()
        for name, part in splits.items():
            self.assertFalse(seen.intersection(part.message_id))
            seen.update(part.message_id)
            self.assertEqual(part.message_id.tolist(), again[name].message_id.tolist())
        self.assertEqual(len(seen), len(clean))

    def test_exact_threshold_ties_and_zero_false_positives(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([.1, .4, .8, .4, .8, .9])
        threshold, curve, details = select_threshold(y, scores, 0.)
        measured = measure(y, scores, threshold)
        self.assertEqual(measured["fp"], 0)
        self.assertEqual(measured["tp"], 1)
        self.assertEqual(threshold, .8)
        for row in curve.itertuples():
            exact = measure(y, scores, row.threshold)
            self.assertEqual(exact["fp"], row.fp)
            self.assertEqual(exact["tp"], row.tp)
        self.assertEqual(details["selected_on"], "calibration")
        self.assertTrue((classify([0., 1.], 1.) == 0).all())

    def test_empirical_fpr_constraint_and_best_recall(self):
        rng = np.random.default_rng(8)
        y = np.r_[np.zeros(100, dtype=int), np.ones(40, dtype=int)]
        scores = rng.random(len(y))
        threshold, curve, details = select_threshold(y, scores, .025)
        result = measure(y, scores, threshold)
        self.assertLessEqual(result["fp"], 2)
        self.assertEqual(result["tp"], int(curve.loc[curve.fp <= 2, "tp"].max()))

    def test_train_only_vocab_and_padding(self):
        vocab = build_vocab(["hello friend hello", "friend hello"], min_freq=1)
        self.assertNotIn("exclusive", vocab)
        encoded = encode_texts(["exclusive hello", "!!!"], vocab, 5)
        self.assertEqual(encoded.shape, (2, 5))
        self.assertEqual(encoded[0, 0], 1)
        self.assertEqual(encoded[0, -1], 0)

    def test_data_path_with_unicode_and_plus_and_bom(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "于沈豪" / "sms+spam+collection"
            folder.mkdir(parents=True)
            (folder / "SMSSpamCollection").write_text("ham\thello\nspam\tclaim prize\n", encoding="utf-8-sig")
            data, info = read_local_data(folder)
            self.assertEqual(data.label.tolist(), ["ham", "spam"])
            self.assertEqual(info["parsed_rows"], 2)

    def test_saved_baseline_matches_inference_api(self):
        texts = ["hello friend see you", "meet tomorrow friend", "claim free prize", "win prize money"]
        vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
        classifier = LogisticRegression().fit(vectorizer.fit_transform(texts), [0, 0, 1, 1])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, root / "model.joblib")
            (root / "manifest.json").write_text(json.dumps({
                "recommended_model": "baseline", "models": {"baseline": {
                    "artifact": "model.joblib", "controlled_threshold": .7}}}), encoding="utf-8")
            backend = SMSPredictor(root)
            actual = backend.predict_batch(texts)
            expected = classifier.predict_proba(vectorizer.transform(texts))[:, 1]
            np.testing.assert_allclose([r["spam_score"] for r in actual], expected)
            self.assertEqual([r["predicted_label"] for r in actual],
                             ["spam" if score > .7 else "ham" for score in expected])
            self.assertEqual(backend.predict_one("hello", threshold=1.)["predicted_label"], "ham")


if __name__ == "__main__":
    unittest.main()
