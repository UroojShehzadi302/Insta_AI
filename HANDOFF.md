# Handoff notes

Each member adds a section here before zipping the project for the next member.

> **Languages:** steps 1–2 (cleaning and preprocessing) are in **R**, as the teacher asked. Steps 3–4 (models and website) are in **Python**. They share data through CSV and JSON files, so nothing else changes for Members 3 and 4.

---

## Step 1: Member 1 (datasets and cleaning), in R

### What I did
- Created the project folder structure, `requirements.txt`, `.gitignore` and `Insta_AI.Rproj` (open it in RStudio).
- Downloaded **3 original datasets** into `data/raw/`. Their sources are in `data/raw/SOURCES.md`.
  - D1: Kaggle Instagram Fake Spammer Genuine Accounts (696 rows)
  - D2: InstaFake fake-v1.0 (1,194 rows)
  - D3: InstaFake automated-v1.0 (1,400 rows). Bots are labelled **Suspicious**.
- Rejected a 5,000-row Hugging Face dataset because it's an expanded copy of D1, not original (see `SOURCES.md`).
- **`R/01_clean_datasets.R`**, which:
  1. renames each dataset's columns to the 12 shared names
  2. converts values (username digit count ÷ length = digit ratio)
  3. sets labels: 0 Normal, 1 Suspicious, 2 Fake
  4. removes rows with missing core values or impossible values (following > 7,500, bio > 150, ratio outside 0–1)
  5. removes duplicates
  6. leaves a column **empty** when the dataset doesn't have it

### Results
| Dataset | Raw rows | Clean rows | Removed | Normal | Suspicious | Fake |
|---------|---------:|-----------:|---------|-------:|-----------:|-----:|
| D1 Kaggle | 696 | 692 | 4 duplicates | 347 | – | 345 |
| D2 InstaFake fake | 1,194 | 1,165 | 29 duplicates | 965 | – | 200 |
| D3 InstaFake automated | 1,400 | 1,393 | 6 duplicates, 1 impossible value | 695 | 698 | – |
| **Total** | 3,290 | **3,250** | | **2,007** | **698** | **545** |

### How to test
RStudio: open `Insta_AI.Rproj` → open `R/01_clean_datasets.R` → click **Source**. Or in a terminal: `Rscript R/01_clean_datasets.R`.
Then `python -m pytest tests/test_cleaning.py` → **3 passed**.

---

## Step 2: Member 2 (hybrid dataset, features, charts), in R

### What I did
- **`R/02_build_hybrid.R`**, which:
  1. combines the 3 cleaned files (3,250 rows)
  2. removes duplicates across datasets, and rows with the same numbers but different labels (0 found)
  3. **known fact:** every D3 account is public, because InstaFake collected their posts and only public posts are visible. So D3 `is_private = 0`.
  4. **fills the other empty values with kNN** (`VIM::kNN`, 5 most similar accounts). Accounts are compared **only by their profile numbers** (using log of the big counts), **never by label or source**.
  5. fixes types again: 0/1 columns, whole numbers, ratios 0–1
  6. caps huge counts at the 99.5th percentile (posts 1,000, followers 296,349, following 7,436) and saves the caps to `models/feature_caps.json`
  7. adds 5 features: `follower_following_ratio`, `posts_per_follower`, `log_followers`, `log_following`, `log_posts`
  8. checks for no empty values and labels only 0/1/2, then saves `data/hybrid/hybrid_dataset.csv`
- **`R/03_charts.R`** (ggplot2) makes 6 charts in `app/static/img/plots/`. Each class always has the same color: Normal blue, Suspicious orange, Fake green.
- `src/features.py` (Python) makes the **same features for live profiles** on the website, using the same caps file. `tests/test_hybrid.py` checks that R and Python give the same feature values.

### Results
| | Normal | Suspicious | Fake | Total |
|---|---:|---:|---:|---:|
| Rows | 2,007 (62%) | 698 (21%) | 545 (17%) | **3,250** |

| Median account | Followers | Following | Posts | Bio length | Digits in username | Profile pic |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 363 | 416 | 37 | 14 | 0.00 | yes |
| Suspicious | 3,243 | 1,885 | 121 | 106 | 0.00 | yes |
| Fake | 39 | 179 | 0 | 0 | 0.22 | no |

### How to test
RStudio: Source `R/02_build_hybrid.R`, then `R/03_charts.R`. Or: `Rscript R/02_build_hybrid.R` and `Rscript R/03_charts.R`.
Then `python -m pytest tests/` → **13 passed**.

### Notes for Member 3 (important)
1. **Train on `C.MODEL_FEATURES` only** (17 columns). Never use `source`, `original_label` or `label` as features.
2. **Balancing is your job**, on the **training split only** (SMOTE inside an `imblearn` Pipeline, or class weights). The saved dataset is left unbalanced on purpose.
3. **Leakage check:** a Random Forest can guess the source dataset from the features **81%** of the time (majority baseline 43%). Each dataset only has some labels, so report test scores **per source** as well as overall, and say in the report that Suspicious comes only from D3 bots.
4. For live prediction, always use `features.profile_to_features(...)` then `features.build_model_input([...])`.
5. The full-name features exist only in D1 (692 rows) and were filled by kNN for the rest, so expect them to matter less.

### Old Python version
An earlier Python version of steps 1–2 is in `archive/python_preprocessing/`, for reference only. It gave the same row counts and caps. **Don't run it.** The R scripts are the official version.
---

## Step 3: Member 3 (Machine Learning, Instagram Fetcher and Prediction), in Python

### What I did

- **`src/train.py`** trains three machine learning models:
  1. Logistic Regression
  2. Random Forest
  3. XGBoost

- Uses the 17 columns from `C.MODEL_FEATURES`.
- Uses a stratified 80/20 train-test split.
- Applies SMOTE inside an imblearn Pipeline on training data.
- Uses 5-fold GridSearchCV to tune model parameters.
- Selects the best model using macro F1 score.
- Saves the best model as `models/best_model.pkl`.
- Saves training results in `models/metrics.json`.

- **`src/evaluate.py`** evaluates the selected model using:
  - Accuracy
  - Macro Precision
  - Macro Recall
  - Macro F1
  - Per-class Precision, Recall and F1
  - Confusion Matrix
  - Feature Importance
  - Per-source evaluation scores

- Saves evaluation results in `models/evaluation.json`.
- Saves confusion matrix and feature importance plots in `app/static/img/plots/`.
- Saves the test data in `models/test_set.csv`.

- **`notebooks/03_model_training.ipynb`** contains the model training and evaluation workflow.

- **`src/instagram_fetcher.py`**:
  - Accepts Instagram usernames and profile URLs.
  - Fetches public Instagram profile information using Instaloader.
  - Caches profile information for 10 minutes.
  - Handles fetching errors using `FetchError`.

- **`src/scam_rules.py`** detects possible scam warning signs:
  - Outside payment requests
  - Unrealistic offers
  - Suspicious links
  - Possible brand copying
  - Empty shops with promotional bios

- **`src/predictor.py`** combines the trained ML model with scam detection rules. It provides:
  - `predict_features()` – predicts using profile features.
  - `check_account()` – fetches a public Instagram profile and predicts its category.
  - `predict_bulk()` – checks multiple accounts.

- Rule-based overrides:
  - Normal + 2 or more matched rules → Suspicious.
  - Suspicious + a strong matched rule → Fake.

### Model Results

| Model | Cross-validation Macro F1 | Test Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.8762 | 0.8868 |
| Random Forest | 0.8806 | 0.8913 |
| XGBoost | 0.8880 | 0.9025 |

**Best Model: XGBoost**

Overall evaluation:

| Metric | Score |
|---|---:|
| Accuracy | 0.9154 |
| Macro Precision | 0.8947 |
| Macro Recall | 0.9110 |
| Macro F1 | 0.9025 |

Per-class results:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 0.95 | 0.92 | 0.94 |
| Suspicious | 0.85 | 0.89 | 0.87 |
| Fake | 0.88 | 0.92 | 0.90 |

### Per-Source Evaluation

| Source | Accuracy | Macro F1 | Test Rows |
|---|---:|---:|---:|
| D1 Kaggle | 0.8571 | 0.5922 | 126 |
| D2 InstaFake Fake | 0.9386 | 0.6261 | 228 |
| D3 InstaFake Automated | 0.9223 | 0.6188 | 296 |

**Important limitation:** Overall test performance is higher than per-source macro F1. The dataset has source-related patterns, and Suspicious accounts come only from D3. Therefore, the model's generalization to completely new Instagram account sources is not guaranteed. These limitations must be mentioned in the final report.

### How to test

Run the following commands from the project root:

```bash
python -m src.train
python -m src.evaluate
python -m pytest tests/ -v
```

The complete test suite currently has **23 passing tests**.

### Important Files for Member 4

- `models/best_model.pkl`
- `models/metrics.json`
- `models/evaluation.json`
- `models/feature_caps.json`
- `models/test_set.csv`
- `app/static/img/plots/confusion_matrix.png`
- `app/static/img/plots/feature_importance.png`
- `src/predictor.py`
- `src/instagram_fetcher.py`
- `src/scam_rules.py`

### Notes for Member 4

1. Import prediction functions from `src.predictor`.
2. Use `check_account()` for a single Instagram username or URL.
3. Use `predict_features()` when the user enters profile information manually.
4. Use `predict_bulk()` for multiple accounts.
5. Display the final label, probabilities and reasons returned by the predictor.
6. Handle `FetchError` when Instagram profile information cannot be fetched.
7. Load model performance information from `models/metrics.json` and `models/evaluation.json`.
8. Show the confusion matrix, feature importance and six EDA charts on the Models page.
9. Clearly mention the dataset source limitation and that Suspicious accounts come only from D3.
10. Live Instagram fetching has not yet been independently verified; it may fail due to Instagram restrictions or network limitations.

---

## Step 4: Member 4 (Flask website), in Python


This update refreshes the Flask website and adds an analytics dashboard with real model evaluation metrics from `models/metrics.json`.

### What's updated
- Modern responsive dark dashboard and redesigned Home, Models, About, Manual Analysis and Results pages.
- New Dashboard page with model benchmark, held-out test-set class distribution, confusion matrix and feature-importance visualizations.
- Model comparison charts for Logistic Regression, Random Forest and XGBoost (accuracy, macro precision, macro recall and macro F1).
- Model metrics are loaded from the project's saved evaluation JSON rather than hard-coded sample values.
- Improved Instagram HTTP 429 message and a visible manual-analysis fallback.

### How to run (Windows PowerShell)
1. Open the project folder.
2. Open the `Insta_AI` folder in VS Code.
3. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
5. Start Flask:
   ```powershell
   python run.py
   ```
6. Open `http://127.0.0.1:5000`.

### Important notes
- The Charts use Chart.js from a CDN, so an internet connection is needed for interactive chart rendering in the browser.
- Dashboard class distribution is calculated from `models/test_set.csv`. It is the held-out evaluation dataset distribution, **not** the count of visitors or live website scans.
- The dashboard does not claim to store live scan history; no scan-history database existed in the supplied project.
- Instagram may rate-limit or restrict automated profile access (including HTTP 429). The website now explains this clearly and provides the manual-analysis fallback. It does not attempt to bypass Instagram restrictions.
- The discontinued Instagram Basic Display API is not integrated. Official Instagram API access has account-type and permission limitations and cannot fetch arbitrary personal accounts on demand.
- A classification is a model estimate, not definitive proof that an account is fake or genuine.
- The original trained model, feature engineering, scam rules, source datasets, and tests have been preserved.

### Optional authenticated Instagram fetching (Instaloader)

The automatic username lookup uses Instaloader, which is an unofficial client and is subject to Instagram access controls and rate limits. It cannot guarantee access to every public profile. The fetcher now reuses one Instaloader context, can load a locally saved session, caches successful lookups, and pauses automatic requests for 15 minutes after an HTTP 429 response.

To create a local session with your own Instagram account:

1. Activate the project's virtual environment.
2. Run `instaloader --login YOUR_INSTAGRAM_USERNAME` in the terminal. Enter your password only at Instaloader's interactive prompt; do not put it in source code, chat, or a `.env` file.
3. Keep the session file in Instaloader's default local config directory. Do not share or upload it.
4. Before starting Flask, set the account name in the same PowerShell terminal: `$env:IG_USERNAME = "YOUR_INSTAGRAM_USERNAME"`.
5. Start the app with `python run.py`.

If no session is configured, the fetcher continues to try anonymous access. A saved session may improve access but does not bypass Instagram's limits or guarantee a successful fetch. If Instagram returns HTTP 429, wait for the cooldown or use Manual Analysis. Never classify an account as fake merely because its data could not be fetched.

The official Instagram APIs are designed for authorized professional (Business/Creator) accounts and do not provide unrestricted access to arbitrary personal accounts. The old Instagram Basic Display API is discontinued. See Meta's [Instagram API documentation](https://www.postman.com/meta/instagram/documentation/6yqw8pt/instagram-api) and Instaloader's [429 troubleshooting guidance](https://instaloader.github.io/troubleshooting.html).
