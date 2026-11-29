"""Compatibility audit: URL-Phish's pre-computed columns vs phishguard.features.

Why this exists: the dataset ships 22 numeric columns, the app extracts 28
features from a raw URL. If the model were trained on the dataset's columns, the
app would have to reproduce them exactly at prediction time. This audit checks,
column by column, whether that is the case.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .data import DATASET_PATH
from .features import extract_features, parse_url

# dataset column -> (our equivalent feature or derived value, short note)
EQUIVALENTS = {
    "url_len": ("url_length", "same definition"),
    "is_ip": ("has_ip_address", "same definition"),
    "subdom_cnt": ("num_subdomains", "same idea; depends on public-suffix handling"),
    "digit_cnt": ("num_digits", "same definition"),
    "dash_cnt": ("num_hyphens", "same definition"),
    "under_cnt": ("num_underscores", "same definition"),
    "digit_ratio": ("digit_ratio", "same definition"),
    "is_https": ("uses_https", "same definition"),
    "path_len": ("path_length", "same definition"),
    "query_len": ("query_length", "same definition"),
    "dom_len": ("hostname_length", "DIFFERENT: dataset = registered domain, ours = full hostname"),
    "dot_cnt": ("num_dots", "DIFFERENT: dataset = dots in whole URL, ours = dots in hostname"),
}
NO_COUNTERPART = ["letter_cnt", "special_cnt", "eq_cnt", "qm_cnt", "amp_cnt", "letter_ratio",
                  "spec_ratio", "slash_cnt", "entropy", "tld_len"]


def audit_feature_compatibility(path: Optional[str] = None, n: int = 5000,
                                seed: int = 0) -> Dict:
    raw = pd.read_csv(path or DATASET_PATH, keep_default_na=False)
    raw = raw.drop_duplicates("url")
    s = raw.sample(min(n, len(raw)), random_state=seed)
    ours = pd.DataFrame([extract_features(u) for u in s["url"]], index=s.index)
    parts = [parse_url(u) for u in s["url"]]

    rows: List[Dict] = []
    for col, (feat, note) in EQUIVALENTS.items():
        rate = float(np.mean(np.isclose(s[col].astype(float), ours[feat])))
        rows.append({"dataset_column": col, "phishguard_feature": feat,
                     "exact_match_rate": round(rate, 4), "note": note})
    # registered domain / tld derived from our own URL parser
    rows.append({"dataset_column": "dom (reference)", "phishguard_feature": "parse_url()['registered']",
                 "exact_match_rate": round(float(np.mean(
                     [p["registered"] == d.lower() for p, d in zip(parts, s["dom"])])), 4),
                 "note": "used only as the split grouping key, not as a model input"})
    rows.append({"dataset_column": "tld (reference)", "phishguard_feature": "parse_url()['tld']",
                 "exact_match_rate": round(float(np.mean(
                     [p["tld"] == t.lower() for p, t in zip(parts, s["tld"])])), 4),
                 "note": "not a model input"})
    for col in NO_COUNTERPART:
        rows.append({"dataset_column": col, "phishguard_feature": None, "exact_match_rate": None,
                     "note": "no counterpart among the 28 PhishGuard features"})
    return {
        "sampled_urls": int(len(s)),
        "decision": ("Model inputs are re-computed from the raw URL with phishguard.features for "
                     "BOTH training and inference. The dataset's pre-computed columns are not used."),
        "columns": rows,
    }


def write_audit(path: Optional[str] = None, out: Optional[Path] = None) -> Dict:
    result = audit_feature_compatibility(path)
    out = Path(out) if out else DATASET_PATH.parent.parent / "models" / "feature_audit.json"
    out.write_text(json.dumps(result, indent=2))
    return result
