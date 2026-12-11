# Insta_AI: Fake & Suspicious Instagram Account Detection

## 1. Problem

Instagram has many pages that are **fake**: empty dummy accounts, accounts that commit fraud, or accounts that sell fake or harmful products. Normal users can't easily tell them apart from real ones.

**Goal:** a user pastes an **Instagram profile URL or username** into our website, and it answers:

| Result | Meaning |
|--------|---------|
| 🟢 **Normal** | Looks like a real, ordinary account |
| 🟡 **Suspicious** | Shows bot or scam behaviour (automated following, spam patterns, scam words in the bio). Be careful. |
| 🔴 **Fake** | Very likely a fake, dummy or spam account |

The result also gives a **confidence score** and the **reasons** (e.g. "follows 7,000 accounts but has 12 followers", "bio asks for payment on WhatsApp").

### How it works

1. Collect **3 original public datasets** of labelled Instagram accounts.
2. Clean each one and merge them into one **hybrid dataset** with the same columns, then clean it again.
3. Train **3 ML models** (Logistic Regression, Random Forest, XGBoost) and keep the best.
4. **Detection:** fetch the profile's public details from the URL or username, turn them into the same features, and run the model. **Scam rules** on the bio and username can raise the result to Suspicious.
5. **Flask website:** a URL/username input and the result card, plus a page showing all 3 models' accuracy, precision, recall and F1 and why each model is used.

---

> **Languages:** data cleaning and preprocessing (steps 1–2) are in **R**. Models, detection and the website (steps 3–4) are in **Python**. They share data through CSV and JSON files.

## 2. Datasets (original data only)

| # | Dataset | Source | Rows | Labels → our classes |
|---|---------|--------|------|----------------------|
| D1 | Instagram Fake Spammer Genuine Accounts | Kaggle (`free4ever1`) | 696 | genuine → Normal, fake/spammer → **Fake** |
| D2 | InstaFake, fake-v1.0 | GitHub `fcakyon/instafake-dataset`, paper arXiv:1910.03090 | 1,194 | real → Normal, fake → **Fake** |
| D3 | InstaFake, automated-v1.0 | Same repo and paper | 1,400 | non-automated → Normal, automated (bot) → **Suspicious** |

- Originals are kept unchanged in `data/raw/`, with sources written down in `data/raw/SOURCES.md`.
- **Rejected:** `nahiar/instagram_bot_detection` (Hugging Face, 5,000 rows). It copies D1's columns and 288 of its rows, gives no source, and appears to be D1 padded with generated rows.

---

## 3. Data cleaning: step 1, each dataset (R: `R/01_clean_datasets.R`)

Each dataset has its own cleaning function that:

- Renames columns to the shared names (Section 4)
- Converts values to the same form (e.g. username digit **count** ÷ length = digit **ratio**, rounded to 2 decimals like D1)
- Maps labels to 0 = Normal, 1 = Suspicious, 2 = Fake, and keeps the original label in `original_label`
- Drops rows with no label or no follower, following or post counts
- Drops impossible values: negative counts, ratios outside 0–1, a bio over 150 characters, following over 7,500 (Instagram's limit)
- Removes exact duplicate rows
- **Leaves a column empty (NaN) if that dataset doesn't have it, and never invents values**
- Writes a cleaning report: how many rows were dropped and why

---

## 4. Hybrid dataset: step 2, merge and clean again (R: `R/02_build_hybrid.R`)

### Shared schema

Only features that can **also be read from a live Instagram profile** are used, so the website can compute them from a URL.

| Feature | Meaning | D1 | D2 | D3 |
|---------|---------|----|----|----|
| `has_profile_pic` | Has a profile picture | ✔ | ✔ | – |
| `username_length` | Characters in username | – | ✔ | ✔ |
| `username_digit_ratio` | Digits ÷ username length | ✔ | ✔ | ✔ |
| `fullname_words` | Words in full name | ✔ | – | – |
| `fullname_digit_ratio` | Digits ÷ full-name length | ✔ | – | – |
| `name_equals_username` | Full name = username | ✔ | – | – |
| `bio_length` | Characters in bio | ✔ | ✔ | ✔ |
| `has_external_url` | Link in bio | ✔ | – | ✔ |
| `is_private` | Private account | ✔ | ✔ | – |
| `posts` | Number of posts | ✔ | ✔ | ✔ |
| `followers` | Number of followers | ✔ | ✔ | ✔ |
| `following` | Number followed | ✔ | ✔ | ✔ |
| `source`, `original_label`, `label` | Tracking + target (0/1/2) | | | |

### Steps

1. Combine `cleaned_d1/d2/d3.csv`.
2. **Clean again after merging:**
   - Remove duplicates across sources
   - Fill values known from how the data was collected (D3 accounts are all public → `is_private = 0`)
   - Fill the remaining empty (–) columns with KNN imputation (`VIM::kNN`, 5 neighbours), using features only, never the label or source
   - Cap extreme follower and post counts on the combined data
   - Check types and that labels are only 0/1/2
3. Add features (`src/features.py`): `follower_following_ratio`, `posts_per_follower`, log of followers, following and posts.
4. Save `data/hybrid/hybrid_dataset.csv` (left unbalanced on purpose) and `models/feature_caps.json`.
5. Balancing is done by Member 3 during training, on the training split only (SMOTE or class weights), so the test set stays real.

> ⚠️ **Watch out for leakage.** Which columns are empty shows which dataset a row came from, and each dataset has only certain labels. For example, an empty `has_profile_pic` means D3, so the label can't be Fake. **Don't add "was missing" indicator columns, and never use `source` as a feature.** Live profiles always have every column, so a model that learned the missing pattern would fail on real input.

---

## 5. Exploring the data (R: `R/03_charts.R`, ggplot2)

- Class counts per dataset and in the hybrid dataset
- Feature distributions for Normal, Suspicious and Fake
- Correlation heatmap; followers vs following coloured by class
- Charts saved to `app/static/img/plots/`

---

## 6. Machine learning: 3 models

| Model | Why we use it |
|-------|---------------|
| **Logistic Regression** | Simple, fast baseline. Shows how far a straight-line rule can separate the classes. Easy to explain. |
| **Random Forest** | Many decision trees vote together. Handles non-linear patterns (e.g. following far more accounts than follow back), resists overfitting and gives feature importance. |
| **XGBoost** | Boosted trees where each tree fixes the previous one's mistakes. Usually the most accurate on table data like ours. |

### Training (`src/train.py`)

- Split the data 80/20, keeping class proportions the same in both parts, and use 5-fold cross-validation
- Balance the classes on the training split only (SMOTE inside an `imblearn` Pipeline, or class weights)
- Report test scores **per source dataset** as well as overall (leakage check, see Section 4)
- Tune settings with GridSearchCV or RandomizedSearchCV
- Score on accuracy, precision, recall and F1 (**macro average** over the 3 classes)
- **Choose the best model by macro F1**, which treats Normal, Suspicious and Fake equally
- Save `models/best_model.pkl` (the whole pipeline, with the scaler inside)
- Save to `models/metrics.json`: all 3 models' scores, the best model, why it won, and why each model is used

### What the metrics mean (shown on the website)

| Metric | Meaning for this project |
|--------|--------------------------|
| **Accuracy** | Out of all accounts, how many got the right class |
| **Precision** | Of the accounts we called Fake, how many really were Fake (high = few real users wrongly flagged) |
| **Recall** | Of all the Fake accounts, how many we caught (high = few fakes missed) |
| **F1 score** | Balance of precision and recall; used to choose the best model |

---

## 7. Detection from a URL or username

```
User input ─▶ instagram_fetcher.py ─▶ features.py ─▶ best_model.pkl ─▶ scam_rules.py ─▶ Result
(URL / @username)   (public profile)      (same features)    (Normal/Susp/Fake + %)   (bio checks)
```

### `src/instagram_fetcher.py`

- Accepts `https://instagram.com/name`, `instagram.com/name/`, `@name` or `name`, and pulls out the username
- Uses **Instaloader** to read public profile details: username, full name, bio, external link, profile picture, private, posts, followers, following
- Caches results for a short time so the same profile isn't fetched again and again
- **Limits:**
  - Instagram blocks or rate-limits requests without a login. Logging in with a **dummy account** (not a personal one) makes fetching more reliable.
  - A numeric user ID needs a logged-in session to look up.
  - If fetching fails, the website shows a **manual form** where the user types the numbers in, and detection still works.
  - Use it only for public profile data and in small amounts. Respect Instagram's terms.

### `src/scam_rules.py`: catching fraud and fake sellers

The datasets have no bio text, so fraud and fake-selling signals are found with rules on the live bio, username and link:

- Payment and contact-outside-Instagram words: "DM to order", "WhatsApp", "Cash App", "EasyPaisa", "JazzCash", "bank transfer", "advance payment"
- Too-good-to-be-true phrases: "100% guaranteed", "double your money", "crypto investment", "giveaway, send fee", "free iPhone"
- Copying a brand: username like `nike_official_sale123`
- Link shorteners and messaging links in the bio (`bit.ly`, `wa.me`, `t.me`)
- New-looking account with no posts but promotional bio

**Final decision:**
- The model gives Normal, Suspicious or Fake with a probability.
- If the model says **Normal** but 2 or more scam rules match, the result becomes **Suspicious**.
- If the model says **Suspicious** and strong scam rules match, the result becomes **Fake**.
- Every matched rule is shown as a reason.

### `src/predictor.py`

```python
check_account(url_or_username) -> {
    "username": "...",
    "label": "Normal" | "Suspicious" | "Fake",
    "probability": {"Normal": 0.08, "Suspicious": 0.21, "Fake": 0.71},
    "reasons": ["No profile picture", "Follows 7,000 but has 12 followers",
                "Bio asks for payment on WhatsApp"],
    "profile": {...fetched details...}
}
predict_features(dict) -> same result, from manually typed numbers
predict_bulk(df) -> DataFrame with label + probability columns
```

---

## 8. Flask website

| Route | Page | Contents |
|-------|------|----------|
| `/` | Home | Big input box for **"Paste Instagram link or username"** and a Check button |
| `/check` | Result | Profile summary (name, followers, following, posts), a 🟢/🟡/🔴 result card with %, reasons list, probability bars |
| `/manual` | Manual check | Form for typing the numbers, used when fetching fails |
| `/bulk` | Bulk check | Upload a CSV of usernames or features, download the results |
| `/models` | Model results | Accuracy, precision, recall and F1 of all 3 models (table + bar chart), best model highlighted with why it won, "why we use it" cards, metric meanings, confusion matrix, feature importance |
| `/about` | About | The datasets, how they were merged, the method, the limits |
| `/api/check` | API | `POST {"query": "username or url"}` returns JSON |

Tech: Flask, Jinja2, Bootstrap 5, Chart.js.

---

## 9. Project structure

```
Insta_AI/
├── data/
│   ├── raw/                       # ORIGINAL datasets, never edited
│   │   ├── SOURCES.md             # where each dataset came from
│   │   ├── kaggle_fake_spammer/   # D1: train.csv, test.csv
│   │   └── instafake/             # D2 + D3 json files + original README
│   ├── processed/                 # cleaned_d1/d2/d3.csv
│   └── hybrid/                    # hybrid_dataset.csv
├── R/                             # data preprocessing in R (Members 1 + 2)
│   ├── 01_clean_datasets.R        # step 1: clean each dataset
│   ├── 02_build_hybrid.R          # step 2: merge + clean again + features
│   └── 03_charts.R                # step 2: EDA charts (ggplot2)
├── notebooks/
│   └── 03_model_training.ipynb
├── src/
│   ├── config.py                  # paths, shared columns, labels
│   ├── features.py                # same features for live profiles (website)
│   ├── train.py                   # 3 models, compare, save best
│   ├── evaluate.py                # metrics, charts
│   ├── instagram_fetcher.py       # URL/username -> public profile data
│   ├── scam_rules.py              # fraud / fake-seller rules on bio
│   └── predictor.py               # final detection
├── models/                        # best_model.pkl, metrics.json, feature_caps.json
├── app/
│   ├── __init__.py
│   ├── routes.py
│   ├── templates/                 # base, index, result, manual, bulk, models, about
│   └── static/                    # css/, js/, img/plots/
├── tests/
│   ├── test_cleaning.py
│   ├── test_hybrid.py
│   ├── test_predictor.py
│   └── test_scam_rules.py
├── archive/python_preprocessing/ # old Python version of steps 1-2 (not used)
├── Insta_AI.Rproj                 # open this in RStudio for the R scripts
├── run.py
├── requirements.txt
├── HANDOFF.md                     # each member's notes for the next one
├── plan.md
└── README.md
```

---

## 10. Build order

| Phase | Task | Output |
|-------|------|--------|
| 1 | Folder structure, download the 3 original datasets, clean each | `data/raw/`, `data/processed/` |
| 2 | Merge into the hybrid dataset, clean again, add features, explore | `data/hybrid/`, EDA charts |
| 3 | Train 3 models, pick best; fetcher, scam rules, predictor | `models/`, `src/predictor.py` |
| 4 | Flask website, full test, README | `app/`, `README.md` |

---

## 11. Success criteria

- All 3 datasets are original and their sources are written down
- The hybrid dataset has no missing values and the same columns from all sources
- The best model reaches **macro F1 ≥ 0.85** on the test set
- Pasting a public profile URL or username returns a result with reasons in a few seconds
- The manual form works when fetching fails
- The models page shows accuracy, precision, recall and F1 for all 3 models, why each is used and why the best won

---

## 12. Team work division (4 members, one after another)

Each member finishes their part, checks it, zips the whole `Insta_AI/` folder (without `.venv/`) and sends it to the next member.

```
Member 1 ──zip──▶ Member 2 ──zip──▶ Member 3 ──zip──▶ Member 4 ──▶ Final project
 Data &            Hybrid &          Models, fetcher,    Flask website
 cleaning          features + EDA    rules, detection    & final report
```

### Summary

| Member | Work | Sends on |
|--------|------|----------|
| **1** | Folder structure, 3 original datasets, `config.py`, clean each dataset | `Insta_AI_step1_cleaning.zip` |
| **2** | Merge into the hybrid dataset, clean again, features, EDA | `Insta_AI_step2_hybrid.zip` |
| **3** | Train LR, RF, XGBoost; pick best by macro F1; Instagram fetcher; scam rules; predictor | `Insta_AI_step3_models.zip` |
| **4** | Flask website (URL input, result card, models page), full test, README | `Insta_AI_final.zip` |

### Member 1: Datasets and cleaning ✅ done

| Task | Files |
|------|-------|
| Folder structure, `requirements.txt`, `.gitignore` | all folders |
| Download the 3 original datasets and record their sources | `data/raw/`, `data/raw/SOURCES.md` |
| Shared paths, columns and labels | `src/config.py` |
| One cleaner per dataset → shared schema (R) | `R/01_clean_datasets.R` |
| Cleaned files | `data/processed/cleaned_d1/d2/d3.csv` |
| Checks | `tests/test_cleaning.py` |

**Done when:** `Rscript R/01_clean_datasets.R` runs and `python -m pytest tests/` passes.

### Member 2: Hybrid dataset, features and EDA ✅ done

| Task | Files |
|------|-------|
| Merge the 3 cleaned files, clean again, fill the empty columns, caps, new features (R) | `R/02_build_hybrid.R` |
| Same features for live profiles (used by the website) | `src/features.py` |
| Final dataset | `data/hybrid/hybrid_dataset.csv` |
| EDA charts (R, ggplot2) | `R/03_charts.R` → `app/static/img/plots/` |
| Checks | `tests/test_hybrid.py` |

**Done when:** the hybrid dataset has no NaN, labels are only 0/1/2, the 6 charts are made, and `python -m pytest tests/` passes.

### Member 3: Models and detection ✅ done

| Task | Files |
|------|-------|
| Train LR, RF, XGBoost; scores; best by macro F1 | `src/train.py`, `src/evaluate.py`, `notebooks/03_model_training.ipynb` |
| Save model (scaler inside) and metrics with "why" texts | `models/` |
| URL/username → profile data (Instaloader, manual fallback) | `src/instagram_fetcher.py` |
| Fraud and fake-seller rules | `src/scam_rules.py` |
| `check_account()`, `predict_features()`, `predict_bulk()` | `src/predictor.py` |
| Checks | `tests/test_predictor.py`, `tests/test_scam_rules.py` |

**Done when:** `check_account("some_public_username")` returns a label, probabilities and reasons, and `predict_features()` works with no internet.

### Member 4: Flask website and final delivery ✅ done

| Task | Files |
|------|-------|
| Flask app + routes (Section 8) | `app/__init__.py`, `app/routes.py`, `run.py` |
| Pages: home (URL box), result, manual, bulk, models, about | `app/templates/*.html` |
| Models page from `metrics.json` with Chart.js | `models.html`, `static/js/main.js` |
| Styling | `app/static/css/style.css` |
| Full test from step 1 to the website | — |
| README with setup steps and screenshots | `README.md` |

**Done when:** `python run.py` opens the site, a username check works, the manual form works, and the models page shows all 3 models.

### Rules for every handoff

1. Zip the whole `Insta_AI/` folder **without `.venv/`**. Each member makes their own virtual environment from `requirements.txt`.
2. Run your part and the tests once more before zipping.
3. Add your notes to `HANDOFF.md`: what you did, files, how to run, problems.
4. Don't rename the shared columns, labels or paths in `config.py`.
5. Keep `requirements.txt` up to date.

> **Tip:** Member 4 can design the HTML pages early with dummy data, and Member 3 can start `scam_rules.py` and `instagram_fetcher.py` early, because they don't need the dataset.

---

## 13. How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

Rscript R/01_clean_datasets.R   # step 1: clean each dataset (R)
Rscript R/02_build_hybrid.R     # step 2: merge + clean again (R)
Rscript R/03_charts.R           # step 2: charts (R)
python -m src.train             # step 3: train, save best model
python run.py                   # step 4: open http://127.0.0.1:5000

python -m pytest tests/         # run all checks
```
