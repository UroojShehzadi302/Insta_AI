# Insta_AI

Detects whether an Instagram account is **Normal**, **Suspicious** or **Fake** from its profile URL or username, using a machine learning model trained on 3 original public datasets, plus scam rules on the bio.

- **Steps 1–2 (data cleaning and preprocessing):** R
- **Steps 3–4 (models, detection, website):** Python

See [plan.md](plan.md) for the full plan and [HANDOFF.md](HANDOFF.md) for each team member's progress.

## Setup

**R** (for steps 1–2): install R and RStudio, then in RStudio run once:
```r
install.packages(c("dplyr", "jsonlite", "VIM", "tidyr", "ggplot2"))
```

**Python** (for checks and steps 3–4):
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

**Option A, in RStudio:** open `Insta_AI.Rproj`, then open each file in the `R/` folder and click **Source**, in this order:
1. `R/01_clean_datasets.R`: clean each dataset
2. `R/02_build_hybrid.R`: merge, clean again, add features
3. `R/03_charts.R`: make the 6 charts

**Option B, in the terminal** (from the `Insta_AI` folder):
```bash
Rscript R/01_clean_datasets.R
Rscript R/02_build_hybrid.R
Rscript R/03_charts.R
```

**Step 3, models (Python):**
```bash
python -m src.train             # trains LR, RF, XGBoost; saves the best to models/best_model.pkl
python -m src.evaluate          # confusion matrix, feature importance, per-source scores
```

**Step 4, website:**
```bash
python run.py                   # then open http://127.0.0.1:5000
```
Pages: Home (check a username or URL), Dashboard, Models, About, and Manual analysis. If Instagram blocks the automatic fetch (HTTP 429), use **Manual analysis**. The dashboard charts use Chart.js from a CDN, so they need an internet connection.

**Checks:**
```bash
python -m pytest tests/         # must show 23 passed
```

**Make the username / URL check work (login with a dummy Instagram account):**

Instagram blocks most profile lookups made without login (HTTP 429). Do this once:
1. Make a dummy Instagram account (never use your personal one).
2. With `(.venv)` active, run `instaloader --login your_dummy_account` and type the password when it asks. It saves a session on your PC; the password is not stored in the project.
3. Copy `.env.example` to `.env` and put the dummy account name in it: `IG_USERNAME=your_dummy_account`
4. Run `python run.py`. The terminal should say `Instagram login session: @your_dummy_account`.

Check a few accounts at a time, not dozens in a row, or Instagram may limit the dummy account. If it says "rate-limiting", wait 15 minutes or restart `python run.py`.
