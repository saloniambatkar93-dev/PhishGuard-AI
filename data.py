"""Dataset loading for PhishGuard AI.

PhishGuard trains on the real **URL-Phish** dataset shipped as ``data/Dataset.csv``
(116,600 labelled URLs; label 0 = legitimate, 1 = phishing). Only the ``url`` and
``label`` columns are used as raw material: every model input is re-computed from the
URL string by :mod:`phishguard.features`, exactly as at prediction time (see
:mod:`phishguard.audit` for why the dataset's own pre-computed columns are not used).

Loading also does the cleaning that protects the evaluation from leakage:

* rows with an empty URL are dropped,
* URLs that appear with *conflicting* labels are dropped entirely,
* exact duplicate URLs are collapsed to one row,
* every URL gets a ``group`` (its registered domain) so that the train/test split can
  keep all URLs of one domain on the same side (see ``model.group_train_test_split``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from .features import parse_url

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "Dataset.csv"

_SAFE = {"0", "safe", "legitimate", "legit", "benign", "good", "no", "false"}
_PHISH = {"1", "phishing", "phish", "bad", "malicious", "yes", "true"}


def _to_int(v) -> int:
    s = str(v).strip().lower()
    if s in _PHISH:
        return 1
    if s in _SAFE:
        return 0
    raise ValueError(f"Unrecognised label value: {v!r}")


def load_dataset_with_report(path: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """Load + clean a labelled URL CSV.

    Returns ``(df, report)``. ``df`` has columns ``url``, ``label`` (0/1) and ``group``.
    ``report`` counts what the cleaning step removed.
    """
    p = Path(path) if path else DATASET_PATH
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    raw = pd.read_csv(p, keep_default_na=False, dtype=str)
    cols = {c.lower().strip(): c for c in raw.columns}
    if "url" not in cols or "label" not in cols:
        raise ValueError("CSV must contain 'url' and 'label' columns.")
    raw = raw.rename(columns={cols[k]: k for k in ("url", "label")})
    has_dom = "dom" in {c.lower().strip() for c in raw.columns}
    if has_dom:
        dom_col = next(c for c in raw.columns if c.lower().strip() == "dom")
        raw = raw.rename(columns={dom_col: "dom"})

    rows_in_file = len(raw)
    raw["url"] = raw["url"].str.strip()
    raw["label"] = raw["label"].map(_to_int)

    empty = raw["url"] == ""
    raw = raw[~empty]

    n_labels = raw.groupby("url")["label"].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    raw = raw[~raw["url"].isin(conflicting)]

    before = len(raw)
    raw = raw.drop_duplicates("url")
    dups_removed = before - len(raw)

    if has_dom:
        group = raw["dom"].str.strip().str.lower()
        missing = group == ""
        if missing.any():
            group = group.where(~missing, raw["url"].map(lambda u: parse_url(u)["registered"]))
    else:
        group = raw["url"].map(lambda u: parse_url(u)["registered"])
    out = pd.DataFrame({"url": raw["url"].values, "label": raw["label"].values.astype(int),
                        "group": group.values}).reset_index(drop=True)

    report = {
        "source_file": p.name,
        "rows_in_file": int(rows_in_file),
        "empty_urls_removed": int(empty.sum()),
        "urls_with_conflicting_labels": int(len(conflicting)),
        "exact_duplicate_urls_removed": int(dups_removed),
        "rows_final": int(len(out)),
        "n_safe": int((out["label"] == 0).sum()),
        "n_phishing": int((out["label"] == 1).sum()),
        "n_groups": int(out["group"].nunique()),
    }
    return out, report


def load_dataset(path: Optional[str] = None) -> pd.DataFrame:
    """Load the cleaned dataset (default: the bundled URL-Phish ``data/Dataset.csv``)."""
    return load_dataset_with_report(path)[0]
