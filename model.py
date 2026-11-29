"""Training, evaluation, persistence and inference for PhishGuard AI."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, explain, features_to_vector, extract_features

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "phishguard_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

LABELS = {0: "Safe", 1: "Phishing"}


def build_matrix(urls: List[str]) -> np.ndarray:
    """The ONE place model inputs are computed - used for training AND inference."""
    return np.array([features_to_vector(u) for u in urls], dtype=float)


def candidate_models(seed: int = 42) -> Dict[str, Pipeline]:
    # The scaler lives inside each Pipeline, so it is fitted on training data only
    # (and only on the training folds during cross-validation) - no scaling leakage.
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ]),
        "Random Forest": Pipeline([
            ("scale", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                           class_weight="balanced", n_jobs=-1, random_state=seed)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scale", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.08,
                                               max_depth=3, random_state=seed)),
        ]),
    }


def group_train_test_split(y: np.ndarray, groups: np.ndarray, test_size: float = 0.2,
                           seed: int = 42):
    """Stratified, group-aware split: all URLs of one registered domain land on the same side.

    A plain random split would put e.g. ``a.weebly.com`` in train and ``b.weebly.com`` in test,
    letting the model memorise domains instead of learning URL patterns.
    Returns ``(train_idx, test_idx)``.
    """
    n_splits = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
    return train_idx, test_idx


def _score(y_true, proba, threshold: float = 0.5) -> Dict:
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, proba)
    idx = np.linspace(0, len(fpr) - 1, num=min(len(fpr), 150)).astype(int)  # keep JSON small
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        "roc_curve": {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()},
    }


def _importances(pipe: Pipeline) -> List[Dict]:
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    else:
        imp = np.abs(clf.coef_[0]) / np.abs(clf.coef_[0]).sum()
    return sorted(({"feature": f, "importance": float(v)} for f, v in zip(FEATURE_NAMES, imp)),
                  key=lambda d: d["importance"], reverse=True)


def _shortcut_stats(df: pd.DataFrame) -> Dict:
    """Class-wise rates of simple URL traits - shows dataset-collection artefacts honestly."""
    out = {}
    for name, lab in (("safe", 0), ("phishing", 1)):
        u = df.loc[df["label"] == lab, "url"]
        out[name] = {
            "https": float(u.str.startswith("https://").mean()),
            "www_prefix": float(u.str.contains(r"^https?://www\.", regex=True).mean()),
            "ends_with_slash": float(u.str.endswith("/").mean()),
            "homepage_only": float(u.str.match(r"^https?://[^/]+/?$").mean()),
        }
    return out


def train_and_save(df: pd.DataFrame, seed: int = 42, test_size: float = 0.2,
                   model_dir: Optional[Path] = None, verbose: bool = True,
                   cv_folds: int = 5, dataset_report: Optional[Dict] = None) -> Dict:
    """Train all candidates, evaluate each on a held-out test set, keep the best.

    Leakage controls
    ----------------
    1. ``df`` must already be de-duplicated (``data.load_dataset`` does this).
    2. Train/test split is stratified and grouped by registered domain; overlap is asserted to be 0.
    3. Model selection uses grouped cross-validation on the TRAIN split only. The test split is
       touched once per model, after fitting, for reporting - never for choosing anything.
    4. Scaling happens inside the Pipeline (fit on training data only).
    5. Features come from the raw URL string only; no dataset column or label feeds the model.
    """
    model_dir = Path(model_dir) if model_dir else MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    if "group" not in df.columns:
        raise ValueError("df needs a 'group' column (use phishguard.data.load_dataset).")
    if df["url"].duplicated().any():
        raise ValueError("df contains duplicate URLs; de-duplicate before training.")

    urls = df["url"].tolist()
    X = build_matrix(urls)
    y = df["label"].to_numpy(dtype=int)
    groups = df["group"].to_numpy()

    tr, te = group_train_test_split(y, groups, test_size=test_size, seed=seed)
    overlap = set(groups[tr]) & set(groups[te])
    assert not overlap, f"{len(overlap)} domains appear in both train and test"
    assert not (set(df["url"].iloc[tr]) & set(df["url"].iloc[te]))
    X_tr, X_te, y_tr, y_te, g_tr = X[tr], X[te], y[tr], y[te], groups[tr]

    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    per_model: Dict[str, Dict] = {}
    fitted: Dict[str, Pipeline] = {}
    comparison = []
    for name, pipe in candidate_models(seed).items():
        t0 = time.time()
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, groups=g_tr, cv=cv, scoring="f1", n_jobs=1)
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        res = _score(y_te, pipe.predict_proba(X_te)[:, 1])
        res["cv_f1_mean"], res["cv_f1_std"] = float(cv_f1.mean()), float(cv_f1.std())
        per_model[name] = res
        comparison.append({"model": name, "cv_f1_mean": res["cv_f1_mean"],
                           "cv_f1_std": res["cv_f1_std"], "test_accuracy": res["accuracy"],
                           "test_precision": res["precision"], "test_recall": res["recall"],
                           "test_f1": res["f1"], "test_roc_auc": res["roc_auc"],
                           "seconds": round(time.time() - t0, 1)})
        if verbose:
            print(f"  {name:<20} CV F1 {cv_f1.mean():.4f} +/- {cv_f1.std():.4f} | test: "
                  f"acc {res['accuracy']:.4f} P {res['precision']:.4f} R {res['recall']:.4f} "
                  f"F1 {res['f1']:.4f}  ({comparison[-1]['seconds']}s)")

    best_name = max(per_model, key=lambda n: per_model[n]["cv_f1_mean"])  # chosen on CV, not test
    best = fitted[best_name]
    best_res = per_model[best_name]

    # Extra honesty check: how does the chosen model do on URLs that are NOT bare homepages?
    proba_best = best.predict_proba(X_te)[:, 1]
    te_urls = df["url"].iloc[te]
    slices = {}
    for sname, mask in (("deep_links_only", ~te_urls.str.match(r"^https?://[^/]+/?$").to_numpy()),
                        ("no_www_prefix", ~te_urls.str.match(r"^https?://www\.").to_numpy())):
        if mask.sum() > 0 and len(set(y_te[mask])) == 2:
            r = _score(y_te[mask], proba_best[mask])
            slices[sname] = {"n": int(mask.sum()), "n_phishing": int(y_te[mask].sum()),
                             **{k: r[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")},
                             "confusion_matrix": r["confusion_matrix"]}

    majority = max((y_te == 0).mean(), (y_te == 1).mean())
    metrics = {
        "best_model": best_name,
        "selection_rule": "highest mean 5-fold grouped cross-validated F1 on the training split",
        "n_samples": int(len(df)),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "class_balance": {"safe": int((y == 0).sum()), "phishing": int((y == 1).sum())},
        "test_class_balance": {"safe": int((y_te == 0).sum()), "phishing": int((y_te == 1).sum())},
        "majority_class_baseline_accuracy": float(majority),
        "accuracy": best_res["accuracy"],
        "precision": best_res["precision"],
        "recall": best_res["recall"],
        "f1": best_res["f1"],
        "roc_auc": best_res["roc_auc"],
        "confusion_matrix": best_res["confusion_matrix"],
        "roc_curve": best_res["roc_curve"],
        "models": {n: {k: v for k, v in r.items()} for n, r in per_model.items()},
        "model_comparison": comparison,
        "feature_importance": _importances(best),
        "feature_names": FEATURE_NAMES,
        "split": {
            "method": "stratified group split by registered domain (StratifiedGroupKFold, 1 of 5 folds held out)",
            "test_size_requested": test_size, "seed": seed,
            "train_groups": int(len(set(groups[tr]))), "test_groups": int(len(set(groups[te]))),
            "domains_in_both_train_and_test": 0,
            "urls_in_both_train_and_test": 0,
            "cv_folds": cv_folds,
        },
        "robustness_slices": slices,
        "dataset_shortcut_stats": _shortcut_stats(df),
        "dataset": dataset_report or {"rows_final": int(len(df))},
        "sklearn_version": sklearn.__version__,
    }

    joblib.dump({"pipeline": best, "feature_names": FEATURE_NAMES, "name": best_name},
                model_dir / MODEL_PATH.name)
    (model_dir / METRICS_PATH.name).write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(f"\nSelected (best CV F1): {best_name}")
        print(f"  Test  Accuracy {metrics['accuracy']:.4f} | Precision {metrics['precision']:.4f} | "
              f"Recall {metrics['recall']:.4f} | F1 {metrics['f1']:.4f} | AUC {metrics['roc_auc']:.4f}")
        print(f"  (majority-class baseline accuracy: {majority:.4f})")
    return metrics


class PhishGuardModel:
    """Thin inference wrapper around the saved scikit-learn pipeline."""

    def __init__(self, bundle: dict):
        self.pipeline: Pipeline = bundle["pipeline"]
        self.name: str = bundle.get("name", "model")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "PhishGuardModel":
        path = Path(path) if path else MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Run `python train.py` first.")
        return cls(joblib.load(path))

    def predict_proba(self, urls: List[str]) -> np.ndarray:
        """Probability of phishing for each URL."""
        return self.pipeline.predict_proba(build_matrix(urls))[:, 1]

    def predict(self, url: str, threshold: float = 0.5) -> Dict:
        p = float(self.predict_proba([url])[0])
        return {
            "url": url,
            "label": LABELS[int(p >= threshold)],
            "phishing_probability": p,
            "safe_probability": 1 - p,
            "features": extract_features(url),
            "findings": explain(url),
        }

    def predict_many(self, urls: List[str], threshold: float = 0.5) -> pd.DataFrame:
        urls = [u for u in (s.strip() for s in urls) if u]
        if not urls:
            return pd.DataFrame(columns=["url", "verdict", "phishing_probability"])
        probs = self.predict_proba(urls)
        return pd.DataFrame({
            "url": urls,
            "verdict": [LABELS[int(p >= threshold)] for p in probs],
            "phishing_probability": np.round(probs, 4),
        })


def load_metrics(path: Optional[Path] = None) -> Optional[Dict]:
    path = Path(path) if path else METRICS_PATH
    if path.exists():
        return json.loads(path.read_text())
    return None
