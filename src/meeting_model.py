"""
Meeting-level sentiment classifier.

Dataset reality: 100 meetings, 6 classes, heavily imbalanced
  mixed-positive 33 | mixed-negative 33 | very-positive 21
  positive 7        | negative 4        | very-negative 2

Fine-tuning a transformer is not viable here.

Strategy:
  Feature group A — SBERT embedding of full transcript (384-dim, MiniLM-L6-v2)
  Feature group B — Structural features (duration, num_speakers, num_utterances,
                    num_topics, num_action_items, sentimentScore)
  Feature group C — Utterance sentiment ratios (ratio_positive, ratio_negative,
                    ratio_neutral) pre-computed in data_loader.to_meeting_df()

Classifier: soft-voting ensemble (LR + SVM + RF), class_weight='balanced'.
Evaluation: stratified 5-fold CV (the only honest eval at this dataset size).

Note: with 2 samples for 'very-negative', expect low recall on that class.
A 3-class bucketing option is provided for better practical accuracy.
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

SBERT_MODEL  = "all-MiniLM-L6-v2"   # 384-dim, ~80 MB
STRUCT_COLS  = [
    "duration", "num_speakers", "num_utterances",
    "num_topics", "num_action_items", "sentiment_score",
    "ratio_positive", "ratio_negative", "ratio_neutral",
]

# Maps fine-grained 6-class labels → 3-class buckets
BUCKET_MAP = {
    "very-positive":  "positive",
    "positive":       "positive",
    "mixed-positive": "mixed",
    "mixed-negative": "mixed",
    "negative":       "negative",
    "very-negative":  "negative",
}


class MeetingSentimentModel:
    def __init__(self, model_dir: str = "models/meeting", use_buckets: bool = False):
        """
        use_buckets=True collapses 6 classes → 3 (positive / mixed / negative)
        for significantly better accuracy given the small, imbalanced dataset.
        """
        self.model_dir   = Path(model_dir)
        self.use_buckets = use_buckets
        self.sbert       = None
        self.pipeline    = None
        self.le          = LabelEncoder()
        self.id2label: Dict[int, str] = {}

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, df: pd.DataFrame) -> dict:
        """
        df must be the output of data_loader.to_meeting_df().
        Returns CV metrics dict.
        """
        self.model_dir.mkdir(parents=True, exist_ok=True)

        raw_labels = df["label"].tolist()
        labels = [BUCKET_MAP[l] for l in raw_labels] if self.use_buckets else raw_labels
        y = self.le.fit_transform(labels)
        classes = self.le.classes_.tolist()
        self.id2label = {i: c for i, c in enumerate(classes)}

        mode = "3-class bucketed" if self.use_buckets else "6-class original"
        print(f"Meeting classifier mode: {mode}")
        print(f"Classes: {classes}")
        _print_dist(labels, "Meeting-level label distribution")

        print("\nLoading sentence-transformer …")
        self.sbert = SentenceTransformer(SBERT_MODEL)
        X = self._build_features(df, fit=True)
        print(f"Feature matrix: {X.shape}")

        self.pipeline = self._build_pipeline()

        # n_splits capped by smallest class size so StratifiedKFold never fails
        min_class = min(np.bincount(y))
        n_splits  = min(5, int(min_class))
        if n_splits < 2:
            n_splits = 2
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv  = cross_validate(
            self.pipeline, X, y,
            cv=skf,
            scoring=["f1_weighted", "accuracy"],
            n_jobs=-1,
        )
        results = {
            "cv_f1_weighted_mean":  float(cv["test_f1_weighted"].mean()),
            "cv_f1_weighted_std":   float(cv["test_f1_weighted"].std()),
            "cv_accuracy_mean":     float(cv["test_accuracy"].mean()),
            "cv_accuracy_std":      float(cv["test_accuracy"].std()),
        }
        print(f"\nCV weighted-F1 : {results['cv_f1_weighted_mean']:.3f} "
              f"± {results['cv_f1_weighted_std']:.3f}")
        print(f"CV accuracy    : {results['cv_accuracy_mean']:.3f} "
              f"± {results['cv_accuracy_std']:.3f}")

        # Final fit on all data
        self.pipeline.fit(X, y)
        self._save(results)
        return results

    # ── Inference ─────────────────────────────────────────────────────────────

    def load(self, model_dir: str = None):
        d = Path(model_dir or self.model_dir)
        self.pipeline    = joblib.load(d / "pipeline.joblib")
        self.le          = joblib.load(d / "label_encoder.joblib")
        self.sbert       = SentenceTransformer(SBERT_MODEL)
        with open(d / "meta.json") as f:
            meta = json.load(f)
        self.id2label    = {int(k): v for k, v in meta["id2label"].items()}
        self.use_buckets = meta["use_buckets"]
        print(f"Meeting model loaded from {d}  (mode: {'3-class' if self.use_buckets else '6-class'})")

    def predict(self, df: pd.DataFrame) -> list[dict]:
        """
        df: one or more rows from to_meeting_df() (without the 'label' column required).
        Returns list of {"label": str, "score": float, "all_scores": {...}}.
        """
        assert self.pipeline and self.sbert, "Call load() before predict()"
        X     = self._build_features(df, fit=False)
        probs = self.pipeline.predict_proba(X)
        classes = self.le.classes_
        results = []
        for row in probs:
            top = int(np.argmax(row))
            results.append({
                "label":      classes[top],
                "score":      float(row[top]),
                "all_scores": {classes[j]: float(p) for j, p in enumerate(row)},
            })
        return results

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build_features(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        # A: SBERT transcript embeddings
        texts    = df["full_transcript"].fillna("").str[:1500].tolist()
        emb      = self.sbert.encode(texts, batch_size=32, show_progress_bar=False)

        # B+C: structural + utterance-ratio features
        struct   = df[STRUCT_COLS].fillna(0).values.astype(float)

        return np.hstack([emb, struct])

    def _build_pipeline(self) -> VotingClassifier:
        lr = Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(
                C=0.3, max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
            )),
        ])
        rf = RandomForestClassifier(
            n_estimators=500, max_depth=5,
            class_weight="balanced", random_state=42,
        )
        # ExtraTreesClassifier gives native probabilities with no inner CV,
        # avoiding CalibratedClassifierCV failures on tiny classes (e.g. very-negative=2)
        et = ExtraTreesClassifier(
            n_estimators=500, max_depth=5,
            class_weight="balanced", random_state=42,
        )
        return VotingClassifier(
            estimators=[("lr", lr), ("rf", rf), ("et", et)],
            voting="soft",
        )

    def _save(self, cv_results: dict):
        joblib.dump(self.pipeline, self.model_dir / "pipeline.joblib")
        joblib.dump(self.le,       self.model_dir / "label_encoder.joblib")
        meta = {
            "id2label":   self.id2label,
            "sbert_model": SBERT_MODEL,
            "use_buckets": self.use_buckets,
            "cv_results":  cv_results,
        }
        with open(self.model_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Meeting model saved to {self.model_dir}")


def _print_dist(labels: list[str], title: str):
    from collections import Counter
    total = len(labels)
    print(f"\n{title}:")
    for k, v in Counter(labels).most_common():
        print(f"  {k:<20} {v:>4}  ({100*v/total:.1f}%)")
