"""Train PhishGuard AI on the real URL-Phish dataset.

Usage:
    python train.py                       # bundled data/Dataset.csv (URL-Phish)
    python train.py --data my_urls.csv    # your own CSV (columns: url,label; optional: dom)
"""
import argparse
from pathlib import Path

from phishguard.data import load_dataset_with_report
from phishguard.model import train_and_save


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PhishGuard AI")
    ap.add_argument("--data", help="CSV with 'url' and 'label' columns (0=safe, 1=phishing). "
                                   "Default: data/Dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    print("PhishGuard AI - training")
    df, rep = load_dataset_with_report(args.data)
    print(f"Source: {rep['source_file']}  rows in file: {rep['rows_in_file']}")
    print(f"Removed: {rep['empty_urls_removed']} empty, {rep['urls_with_conflicting_labels']} "
          f"conflicting-label URLs, {rep['exact_duplicate_urls_removed']} exact duplicates")
    print(f"Dataset: {len(df)} URLs  (safe={rep['n_safe']}, phishing={rep['n_phishing']}, "
          f"domains={rep['n_groups']})")

    print("\nGrouped cross-validation (train split) + held-out test evaluation...")
    train_and_save(df, seed=args.seed, test_size=args.test_size, dataset_report=rep)
    print("\nModel + metrics saved to models/.  Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
