# 🛡️ PhishGuard AI

Paste a website link and PhishGuard AI tells you whether it looks **Safe** or **Phishing**, with a
probability score and a plain-language explanation of *why*.

Built with **Python**, **Streamlit** and **scikit-learn**.

- Analyses the URL *text* only. It never opens or contacts the link, so checking a malicious URL is safe.
- 28 hand-crafted URL features (length, IP addresses, `@` tricks, punycode, suspicious TLDs, brand
  impersonation, sensitive keywords, entropy, ...), computed from the raw URL **identically at training and prediction time**.
- Trained on the real **URL-Phish** dataset (see [Dataset](#dataset)). Compares Logistic Regression, Random Forest and
  Gradient Boosting, then evaluates each on a held-out, domain-disjoint test set.
- Streamlit UI with a risk gauge, explainable findings, batch scanning, CSV export and a model-insights dashboard
  showing the real evaluation results (accuracy, precision, recall, F1, confusion matrices, ROC).
- Works fully offline. First run trains the model automatically if it is missing (takes a few minutes).

## Quick start

Requires **Python 3.9 or newer**.

```bash
unzip phishguard-ai.zip
cd phishguard-ai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                    # optional: retrain (about 3-4 minutes); a trained model is included
streamlit run app.py
```

Streamlit prints a local address (normally http://localhost:8501).

## Using the app

| Tab | What it does |
|-----|--------------|
| 🔍 **Scan a URL** | Enter one link, get a verdict, probability gauge, and the reasons behind it. Recent scans can be downloaded as CSV. |
| 📄 **Batch scan** | Paste many URLs (one per line) or upload a CSV with a `url` column. Download the results. |
| 📊 **Model insights** | Real test-set results for all three models: accuracy, precision, recall, F1, ROC AUC, per-model confusion matrix, ROC curves, feature importance, leakage controls, dataset cleaning report, harder test slices. |
| ℹ️ **How it works** | Short explanation and limitations. |

The sidebar has one-click example URLs and a **phishing threshold** slider. Lowering it makes the
detector more cautious (catches more phishing, raises more false alarms).

## Dataset

**URL-Phish: A Feature-Engineered Dataset for Phishing Detection** (v2, March 2026), by Dam Minh Linh and Tran Cong Hung,
Mendeley Data, DOI [10.17632/65z9twcx3r](https://doi.org/10.17632/65z9twcx3r) (v2: <https://data.mendeley.com/datasets/65z9twcx3r/2>).
It is reported to be released under CC BY 4.0; check the Mendeley page for the authoritative licence before redistributing.
The accompanying paper is *A feature-engineered dataset of benign and phishing URLs for machine learning and large language
models evaluation* (Dam Minh Linh, Tran Cong Hung; see <https://pmc.ncbi.nlm.nih.gov/articles/PMC12552964/>).

According to the dataset description, benign URLs come from the Research Organization Registry (ROR, via Zenodo) and phishing URLs
from PhishTank (collected Nov 2024 to Sep 2025). The bundled file is `data/Dataset.csv` (116,600 rows, label `0` = benign, `1` = phishing).

What PhishGuard does with it (`phishguard/data.py`):

| Step | Result |
|------|--------|
| Rows in file | 116,600 |
| Empty URLs removed | 0 |
| URLs with conflicting labels removed | 0 |
| Exact duplicate URLs removed | 1,369 |
| **Clean URLs used** | **115,231** (98,641 safe / 16,590 phishing, 90,859 distinct domains) |

### Feature compatibility (dataset columns vs PhishGuard features)

The dataset ships 22 pre-computed numeric columns; PhishGuard extracts 28 features from the raw URL. They were audited column by
column (`python audit_features.py`, results in `models/feature_audit.json`):

- 9 columns are defined identically and match PhishGuard's features on 100% of sampled URLs (`url_len`, `is_ip`, `digit_cnt`, `dash_cnt`, `under_cnt`, `digit_ratio`, `is_https`, `path_len`, `query_len`).
- `subdom_cnt` is the same idea but matches only about 86% of the time, because PhishGuard's small public-suffix list does not know suffixes such as `ac.jp`, `go.tz` or `co.kr`.
- `dom_len` and `dot_cnt` are defined differently; 10 other columns (`letter_cnt`, `entropy`, `slash_cnt`, ...) have no PhishGuard counterpart.

**Decision:** the dataset's pre-computed columns are *not* fed to the model, because the app could not reproduce them exactly from a
pasted URL. The model is trained on features that `phishguard/features.py` computes from the raw `url` string, and uses the same
function (`model.build_matrix`) when you scan a URL. Training and inference therefore cannot disagree about feature definitions.
The dataset's `dom` column is used only as the grouping key for the train/test split, never as a model input.

## Evaluation

Run `python train.py` to reproduce. Everything below is read from `models/metrics.json`; nothing is hand-edited.

**Leakage controls**

1. Exact duplicates removed and conflicting labels dropped *before* splitting.
2. **Stratified group split by registered domain** (1 of 5 `StratifiedGroupKFold` folds held out, seed 42). All URLs of a domain
   are on one side only: 72,659 train domains, 18,200 test domains, **0** shared, **0** shared URLs (asserted in code and tests).
3. Model selection uses 5-fold grouped cross-validation on the **training split only**. The test set is never used to choose a model.
4. `StandardScaler` sits inside each scikit-learn `Pipeline`, so it is fitted on training data only.
5. The deployed model is the one that was evaluated (trained on the training split only; it is not refit on the test data).
6. `tests/test_model.py` re-scores the bundled model on the held-out split and checks it reproduces `metrics.json` exactly.

**Test set:** 23,045 URLs (19,727 safe / 3,318 phishing). Always predicting "Safe" would score
85.60% accuracy, so read precision/recall/F1 (phishing class), not accuracy alone.

| Model | CV F1 (train) | Accuracy | Precision | Recall | F1 | ROC AUC | TN / FP / FN / TP |
|-------|---------------|----------|-----------|--------|----|---------|-------------------|
| Logistic Regression | 0.652 ± 0.073 | 88.30% | 55.79% | 90.20% | 68.94% | 0.960 | 17,355 / 2,372 / 325 / 2,993 |
| Random Forest **(selected)** | 0.886 ± 0.020 | 96.88% | 88.01% | 90.72% | 89.34% | 0.986 | 19,317 / 410 / 308 / 3,010 |
| Gradient Boosting | 0.822 ± 0.119 | 96.72% | 92.42% | 84.12% | 88.07% | 0.983 | 19,498 / 229 / 527 / 2,791 |

The selected model (Random Forest) was chosen by cross-validated F1 on the training split. Its confusion matrix on the test set
is TN 19,317, FP 410, FN 308, TP 3,010. Cross-validated F1 varies noticeably between folds
(see the ± column) because a few very large domains (for example `weebly.com`, `pages.dev`) land wholly in single folds.
Results come from a single split with one seed; no confidence intervals are reported.

**Harder slices of the test set (selected model):**

| Slice | URLs | Accuracy | Precision | Recall | F1 |
|-------|------|----------|-----------|--------|----|
| Excluding bare homepages | 6,338 | 95.01% | 86.68% | 93.63% | 90.02% |
| Excluding `www.` URLs | 7,896 | 93.01% | 91.51% | 91.51% | 91.51% |

## Limitations (please read)

- **The two classes were collected differently.** Safe URLs come from a registry of research organisations; phishing URLs come from
  PhishTank. In this data 75.92% of safe URLs start with `www.` versus 2.53% of phishing URLs,
  75.95% of safe URLs are bare homepages versus 41.93% of phishing URLs, and only
  34.94% of safe URLs use https versus 91.43% of phishing URLs. The model partly learns these collection
  habits (`uses_https` is its single most important feature), so **the scores above measure separation of this dataset's two sources, not
  general phishing detection.** Expect worse results on URLs from other sources.
- **Legitimate https links can be flagged.** For example, the bundled model scored `https://github.com/scikit-learn/scikit-learn` as likely phishing,
  because most safe training URLs are plain homepages and most phishing training URLs use https. Verify with another source before trusting a "Phishing" verdict on a well-known site.
- **The safe class is mostly institutional sites.** Per the dataset description its benign URLs come from a registry of research organisations, so mainstream consumer sites (banks, shops, social networks, web apps) are poorly represented.
- **Imbalanced data** (16,590 phishing vs 98,641 safe, about 1 in 6). Logistic Regression and Random Forest use `class_weight="balanced"`; Gradient Boosting does not. The default threshold is 0.5; use the sidebar slider to trade precision against recall.
- **Time drift.** Phishing was collected Nov 2024 to Sep 2025; attacker tactics change.
- Only the URL string is analysed. Page content, TLS certificates, domain age and blocklists are not checked.
- A brand-new phishing site with a clean-looking URL can be missed; an unusual but legitimate URL can be flagged.
- `subdom_cnt` differs from PhishGuard's sub-domain count on about 14% of URLs because of public-suffix handling (see above). This does not cause train/inference skew, but it means PhishGuard's features are not a drop-in match for the dataset's columns.
- Treat results as a quick first check, not a guarantee. When in doubt, type the site's address yourself instead of clicking a link.

Suggested next steps for real-world use: add benign URLs from broad sources (e.g. the Tranco list, including deep links on https sites) and
phishing URLs from additional feeds (e.g. OpenPhish), then retrain with `python train.py --data your_urls.csv` and compare.

## Project structure

```
phishguard-ai/
├── app.py                  # Streamlit web app
├── train.py                # Training + evaluation script
├── audit_features.py       # Dataset-column vs PhishGuard-feature compatibility audit
├── requirements.txt
├── README.md
├── conftest.py             # lets pytest import the package
├── phishguard/
│   ├── features.py         # URL parsing, 28 features, explanations
│   ├── data.py             # URL-Phish loader: cleaning, de-duplication, domain grouping
│   ├── audit.py            # feature compatibility audit
│   └── model.py            # grouped split, training, evaluation, saving, inference
├── models/
│   ├── phishguard_model.joblib   # trained pipeline
│   ├── metrics.json              # evaluation results shown in the UI
│   └── feature_audit.json        # dataset vs PhishGuard feature audit
├── data/
│   └── Dataset.csv         # URL-Phish v2 (see Dataset section)
├── tests/                  # data, features, audit, model, Streamlit UI tests
└── .streamlit/config.toml  # theme and server settings
```

## Train on your own data

Create a CSV with `url` and `label` columns (`0`/`safe`/`legitimate` or `1`/`phishing`). An optional `dom` column is used as the split-grouping key;
otherwise the registered domain is derived from the URL.

```csv
url,label
https://www.wikipedia.org/,safe
http://secure-paypal-login.xyz/verify,phishing
```

```bash
python train.py --data my_urls.csv
```

Options: `--seed 123`, `--test-size 0.2`. Restart the Streamlit app afterwards so it loads the new model.

## Run the tests

```bash
pytest -q
```

## Troubleshooting

- **`streamlit: command not found`**: use `python -m streamlit run app.py`.
- **`No trained model`**: run `python train.py` (the app also trains one automatically on first launch).
- **Port already in use**: `streamlit run app.py --server.port 8502`.
- **Unpickling or version warnings** after upgrading scikit-learn: run `python train.py` again to rebuild the model.

## License

Code: MIT. The URL-Phish dataset has its own licence and attribution requirements (see the Dataset section).
