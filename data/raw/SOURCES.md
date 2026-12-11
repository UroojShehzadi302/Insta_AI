# Original datasets

The files in this folder are the original downloads. **Never edit them.** All cleaning happens in `src/data_cleaning.py`, which writes to `data/processed/`.

| # | Folder / files | Dataset | Where it came from | Rows | Labels |
|---|----------------|---------|--------------------|------|--------|
| D1 | `kaggle_fake_spammer/train.csv`, `test.csv` | Instagram Fake Spammer Genuine Accounts | Kaggle (`free4ever1/instagram-fake-spammer-genuine-accounts`), downloaded from the GitHub mirror `harshgeek4coder/18CSC305J_AI_Insta_Fake_Profile_Detection` | 576 + 120 = 696 | `fake`: 0 genuine, 1 fake/spammer (348 each) |
| D2 | `instafake/fakeAccountData.json`, `realAccountData.json` | InstaFake, fake-v1.0 | GitHub `fcakyon/instafake-dataset`. Paper: Akyon & Kalfaoglu, *Instagram Fake and Automated Account Detection*, 2019 (arXiv:1910.03090). Labelled by hand. | 200 fake + 994 real | `isFake` |
| D3 | `instafake/automatedAccountData.json`, `nonautomatedAccountData.json` | InstaFake, automated-v1.0 | Same repo and paper as D2 | 700 automated + 700 non-automated | `automatedBehaviour` |

`instafake/README.md` is the original README from the InstaFake repo, which explains every column.

## How the labels map to our 3 classes

| Our class | Comes from |
|-----------|-----------|
| **Normal** (0) | D1 genuine, D2 real, D3 non-automated |
| **Suspicious** (1) | D3 automated (bot-run accounts: follow-for-follow, auto-likes, spam) |
| **Fake** (2) | D1 fake/spammer, D2 fake |

## Dataset rejected

`nahiar/instagram_bot_detection` on Hugging Face (5,000 rows) was **not used**. It has exactly the same columns as D1, 288 of its rows are exact copies of D1 rows, it is "perfectly balanced" at 2,500/2,500, and it gives no collection source. It looks like D1 expanded with generated rows, not original data.

Downloaded on 2026-11-19.
