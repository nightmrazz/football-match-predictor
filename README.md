# Football Match Outcome and Goals Predictor

A machine learning project that estimates, for a football match:

- home win / draw / away win probabilities
- expected goals for each team
- the most likely exact scoreline

It's built on real historical results (Premier League and La Liga from 2014-15, plus the current 2026-27 season
for up-to-date predictions), with chronological validation, no information leakage, and honest reporting.

**Result in one paragraph.** On the untouched 2025-26 test season (760 matches), the selected model (Poisson
regression for goals → scoreline probability matrix) reaches a log loss of **1.015** vs **1.066** for a baseline that predicts historical
outcome frequencies. The 95% bootstrap interval of the improvement is [−0.074, −0.027]. It picks the winner in 50.4% of matches,
vs 45.8% for "always home win". Logistic Regression, Random Forest and XGBoost perform within noise of each other.
Draws are never the single most likely outcome, and exact scores are right in only ~14% of matches.

```bash
python -m src.predict --home "Arsenal" --away "Chelsea"
```

```text
Arsenal (home) vs Chelsea (away)
Based on league results through 2026-10-21, as if the match were played next.
Transfers, injuries and line-ups are not included. Run `python -m src.data_loader update` for the latest results.

Outcome probabilities (Poisson goals model)   [Logistic Regression for comparison]
  Arsenal win                   65.2%        [ 66.1%]
  Draw                          19.8%        [ 21.1%]
  Chelsea win                   15.0%        [ 12.8%]

Expected goals (average over many hypothetical replays, not a score):
  Arsenal                      2.11
  Chelsea                      0.90

Most likely exact scores:
  2-0   11.0%
  1-0   10.4%
  2-1    9.9%
  1-1    9.4%
  3-0    7.7%
  (Even the most likely score has only a 11% chance.)
```

## Problem statement

Given only information available **before kickoff**, predict the match outcome distribution and the
goals each side is likely to score. Football is low-scoring and noisy. Even a good model will be
wrong on individual matches often, so the focus is on **probability quality** (log loss, Brier score,
calibration) and not just accuracy.

## Data source

[football-data.co.uk](https://www.football-data.co.uk) publishes one CSV per league per season:
`https://www.football-data.co.uk/mmz4281/{season}/{league}.csv`. A column key is at
<https://www.football-data.co.uk/notes.txt>.

| Setting | Value |
|---|---|
| Leagues | `E0` English Premier League, `SP1` Spanish La Liga |
| Seasons | 2014-15 to 2025-26 (12 complete seasons each) for modelling and evaluation |
| Current season | 2026-27, in progress: refreshed with `update`, used only as recent history for predictions |

**Columns used**

| Group | Columns | Notes |
|---|---|---|
| Identifiers | `Div`, `Date`, `Time`, `HomeTeam`, `AwayTeam` | `Time` only exists from 2019-20 |
| Targets | `FTHG`, `FTAG`, `FTR` | full-time home goals, away goals, result (H/D/A) |
| Post-match stats | `HS`, `AS`, `HST`, `AST` | shots / shots on target. **Never** used for the same match, only as lagged features from earlier matches |

The raw files also contain referee, cards, corners and many bookmaker odds columns. These stay in `data/raw/` but are
ignored for now. Betting odds may be added later as a benchmark, not as an initial model input.

**Quirks handled by the loader**

- Dates are `dd/mm/yy` before ~2017-18 and `dd/mm/yyyy` afterwards. Formats are chosen explicitly so
  day and month can't be swapped silently.
- Recent files start with a UTF-8 byte-order mark.
- Some files end with empty `,,,,` rows.
- The column count varies by season (61–120 columns) as bookmakers come and go.

**Licensing and usage.** The data is free to download for personal and research use. The site doesn't publish
a formal open-data licence, so the raw files are **not redistributed** in this repository. Anyone can
regenerate them with the download command below. If you publish work using it, credit football-data.co.uk.
Files are sometimes corrected after publication, so `data/raw/manifest.csv` records the
SHA-256 checksum and download time of every file.

**Known data limitations**

- Results and basic stats only. No line-ups, injuries, transfers or player-level data.
- Team names are the site's spellings (e.g. `Man United`, `Ath Madrid`).
- 2019-20 matches after the COVID suspension and most of 2020-21 were played without crowds, which
  reduced home advantage. Models should be checked for sensitivity to this period.
- Promoted and relegated teams mean each season has teams with little or no recent top-flight history.

## Project structure

```
football-match-predictor/
├── data/
│   ├── raw/          # exact downloaded bytes, one folder per league + manifest.csv (git-ignored)
│   └── processed/    # matches.csv (cleaned) and features.csv (model input) (git-ignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_experiments.ipynb
├── src/
│   ├── data_loader.py          # download, load, validate
│   ├── preprocessing.py        # chronological train / validation / test split
│   ├── feature_engineering.py  # pre-match rolling features + targets
│   ├── evaluate.py             # metrics: log loss, Brier, RPS, calibration, goals errors
│   ├── train_classifier.py     # baselines, Logistic Regression, Random Forest, XGBoost
│   ├── train_goals_model.py    # Poisson goals models + score matrix
│   ├── final_evaluation.py     # one-time test-season evaluation, saves final models
│   ├── experiment_xg.py        # shot / shot-based xG feature experiment (validation only)
│   └── predict.py              # command-line prediction interface
├── tests/
│   ├── test_data_loader.py
│   ├── test_feature_engineering.py
│   ├── test_models.py
│   └── test_predict.py
├── models/           # trained artifacts (git-ignored)
├── reports/          # figures and result tables
├── requirements.txt
└── pytest.ini
```

## Setup (clean environment)

Requires Python 3.13 (other recent 3.x versions will probably work but aren't tested).

```bash
cd football-match-predictor
python -m venv .venv
```

Activate it. Windows PowerShell: `.\.venv\Scripts\Activate.ps1`. macOS/Linux: `source .venv/bin/activate`.

```bash
pip install -r requirements.txt
```

## Data preparation

```bash
python -m src.data_loader download
```

```bash
python -m src.data_loader prepare
```

`download` saves 26 files (2 leagues × 13 seasons) to `data/raw/<league>/<season>.csv`. Complete seasons that
already exist are skipped (`--overwrite` re-downloads them). The current season is always re-downloaded. `prepare` loads,
validates and combines them into `data/processed/matches.csv`. If validation fails, the command stops and lists every
problem it found.

### Keeping the data up to date

During the season, refresh the current season's results before predicting:

```bash
python -m src.data_loader update
```

This re-downloads the current season, re-validates everything, and rebuilds `features.csv`. The models aren't retrained:
new results reach predictions through the features (team form), so updating is cheap. Because features use only
earlier matches, adding new matches never changes the features of past matches. This was verified when 2026-27 was
added: all 9,120 historical feature rows stayed identical.

**When a season ends** (e.g. 2026-27 in May 2027):
1. In `src/data_loader.py`, add `"2627"` to `SEASONS` (via the `range` end) and set `CURRENT_SEASON = "2728"`.
2. In `src/preprocessing.py`, assign the finished season to a split. Following the same protocol, the old test season
   joins training, the old validation season moves into train, the finished season becomes the new test season, and
   the one before it becomes validation.
3. Re-run the full reproduction sequence below. Report the new test results as a *new* evaluation, alongside the old one.

**No network access?** Download each URL in the table above by hand (e.g.
`https://www.football-data.co.uk/mmz4281/2425/E0.csv`), save it as `data/raw/E0/2425.csv`, then run
`prepare`.

### Validation checks

`prepare` refuses to write the processed file unless all of these hold:

- required columns present, no missing teams, dates, goals or results
- goals are non-negative and `FTR` agrees with the score
- no team plays itself, no duplicate matches, each home/away pairing occurs once per season
- every date falls inside its season's window
- exactly 380 matches per league-season

### Dataset summary

Actual output of `prepare` (data downloaded 2026-10-25):

| | |
|---|---|
| Matches | 9,120 in complete seasons (2 leagues × 12 seasons × 380), plus the current season (159 as of 2026-10-21) |
| Date range | 2014-08-16 to 2026-05-24 |
| Distinct teams | 67 in complete seasons (69 including 2026-27: Coventry and Santander are new) |
| Missing values | only `Time` (3,800 rows = all seasons before 2019-20, where the column doesn't exist) |

| League | Home win | Draw | Away win |
|---|---|---|---|
| Premier League | 44.4% | 23.8% | 31.8% |
| La Liga | 45.7% | 25.9% | 28.5% |

On average the home team scores 1.52 goals and the away team 1.20, a first sign of home advantage.
Draws are the minority class (~25%), which matters later because classifiers rarely predict them.

## Exploratory data analysis

[`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) analyses **only the training seasons
(2014-15 to 2023-24, 7,600 matches)**, so the validation and test seasons can't influence later design decisions.
Figures are saved to `reports/figures/`.

Key findings:

- **Class imbalance:** home 45.2% / draw 24.7% / away 30.1%. Always predicting "home win" scores 45.2% accuracy, which is the bar to beat.
- **Home advantage** (home teams average 1.52 goals vs 1.19 away) nearly disappeared in the Premier League in 2020-21,
  played without crowds.
- **Goals are close to Poisson** (variance/mean ≈ 1.13–1.15), which supports a Poisson goals model as a starting point.
- **Recent form matters:** if the home team's points per game over its last 5 matches is more than 1.5 higher than the away team's, the home side wins 72.8%;
  if it's more than 1.5 lower, 26.3%.
- **Recent scoring is a weak predictor** of next-match goals (Spearman ≈ 0.19).
- **Data quality:** one source error (shots on target > shots, Newcastle v West Ham 2021-08-15). Extreme scores are real and kept.

![Outcome vs form](reports/figures/form_vs_outcome.png)

To re-run the notebook: open it in Jupyter (`jupyter lab`, then Run All), or execute it headless:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
```

## Feature engineering

```bash
python -m src.feature_engineering
```

This writes `data/processed/features.csv`: one row per match with identifiers, the split name, 26 pre-match features
and three targets.

**Leakage rule.** A match's features use only matches played strictly before it. Every rolling window is applied
after `shift(1)`, so a match's own result never enters its own features. `tests/test_feature_engineering.py` checks this
directly: it changes one match's result and asserts that the features of that match and all earlier matches stay
identical. The test was also confirmed to fail when `shift(1)` is removed.

Features are computed for both teams (`home_*`, `away_*`):

| Feature | Meaning | Why |
|---|---|---|
| `ppg_5`, `gf_5`, `ga_5` | points per game, goals for / against over the previous 5 matches | recent form |
| `sot_for_5`, `sot_against_5` | shots on target for / against, previous 5 matches | less noisy than goals |
| `ppg_20`, `gf_20`, `ga_20` | the same over 20 matches | longer-term team strength |
| `venue_ppg_5`, `venue_gf_5`, `venue_ga_5` | home team: previous 5 *home* matches; away team: previous 5 *away* matches | venue-specific form |
| `rest_days` | days since the team's previous league match (capped at 30) | fatigue |
| `hist_matches` | number of previous matches in the data (capped at 38) | tells the model how reliable the other features are |

Rolling windows carry over between seasons, since a team's late-season form is informative for the next season's start.

**Fallback for teams with little history.** With fewer than 5 (or 20) previous matches, the average uses the matches
that exist. With none at all (a team's first appearance in the data, i.e. a newly promoted team) the feature stays
missing and `hist_matches = 0`. Missing values will be imputed by a preprocessing step fitted on the training split only.
Imputing a league-average value without the flag would be misleading: on the training data, teams in their first match
earned 0.92 points per game at home vs 1.61 for established teams (only ~25 such matches, so weak evidence).

**Targets** (separate columns, never used as features): `outcome` (`HOME_WIN` / `DRAW` / `AWAY_WIN`),
`home_goals`, `away_goals`.

### Chronological split

| Split | Seasons | Matches | Dates |
|---|---|---|---|
| warm-up | 2014-15 | 760 | 2014-08-16 – 2015-05-24 |
| train | 2015-16 – 2023-24 | 6,840 | 2015-08-08 – 2024-05-26 |
| validation | 2024-25 | 760 | 2024-08-15 – 2025-05-25 |
| test | 2025-26 | 760 | 2025-08-15 – 2026-05-24 |
| live | 2026-27 (in progress) | 159 as of 2026-10-21 | 2026-08-15 – … |

The warm-up season only supplies history for the rolling features. It's excluded from training because every team
starts it with an empty history. Model selection uses validation only. The test season is used once, at the end.
The live season is never used for training or evaluation, only as recent history when predicting.

### Shot volume and shot-based xG (experiment, not adopted)

`features.csv` also contains 12 extra columns that the models don't currently use: `shots_for_5`, `shots_against_5`,
`xg_for_5`, `xg_against_5`, `xg_for_20`, `xg_against_20` for each side. Shot-based xG is
`a × shots on target + b × shots off target`, with `a` and `b` fitted on the warm-up season (2014-15) only.
The fit gives **0.312 goals per shot on target and 0 per shot off target**. That's expected rather than a bug: every goal
counts as a shot on target, so off-target shots never produce a goal in the same match. With match-level totals,
"shot-based xG" therefore reduces to a scaled shots-on-target count. Real xG needs the location and type of every shot.

```bash
python -m src.experiment_xg
```

Decision rule, fixed before running: a feature set replaces the current one only if the primary model's validation
log loss improves **and** the 95% paired-bootstrap interval lies entirely below 0.

| Feature set (validation 2024-25) | Features | Log loss | Difference vs current | 95% interval |
|---|---|---|---|---|
| current | 26 | 0.9842 | — | — |
| + shots | 30 | 0.9840 | −0.0002 | [−0.0045, +0.0040] |
| + shot-based xG | 34 | 0.9808 | −0.0034 | [−0.0079, +0.0012] |
| + shots + xG | 38 | 0.9812 | −0.0030 | [−0.0085, +0.0023] |

No set met the rule, so the model keeps the current 26 features. The xG set shows a small, consistent but inconclusive
gain. It was similar on the 2026-27 season so far, which played no part in the decision (−0.003, interval
[−0.011, +0.005]). The prediction CLI still shows each team's recent shot-based xG as context.
The tests check that these features contain no information from the current or later matches.

### Feature check ([`notebooks/02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb), train split only)

- Every feature relates to the outcome in the expected direction.
- 20-match features are the strongest single signals (|Spearman ρ| ≈ 0.21–0.26 with home points), stronger than the 5-match versions.
- Shots on target over 5 matches is slightly more informative than goals over 5 matches.
- `rest_days` is nearly uninformative (|ρ| < 0.03), probably because cup and European matches aren't in the data.
- `ppg_20` and `gf_20` are strongly correlated (ρ = 0.81). Logistic Regression will need regularisation.

## Models and validation results

```bash
python -m src.train_classifier
```

```bash
python -m src.train_goals_model
```

All models are fitted on the **train** split. They're compared, and hyperparameters chosen, on the **validation** season
(2024-25, 760 matches) only. A deliberately small grid of 2–3 values per model avoids overfitting the validation season.
Preprocessing (median imputation, scaling) sits inside each scikit-learn pipeline, so it's fitted on training data only.
Seeds are fixed (`random_state=42`). A full rebuild in a fresh environment reproduced every result. The only differences were in the
16th significant digit for Random Forest, caused by floating-point summation order in parallel tree building.
Trained models go to `models/` (git-ignored), and comparison tables to `reports/*_validation.csv`.

**Metrics.** Class order is HOME_WIN, DRAW, AWAY_WIN.
- Log loss.
- Multiclass Brier score: sum over the 3 classes of squared errors, averaged over matches. Range 0–2; uniform guessing scores 0.667.
- Ranked probability score (RPS): accounts for outcome order. Range 0–1.
- Accuracy, balanced accuracy and macro-F1.
- Calibration curves.
- For goals: MAE, RMSE and mean Poisson deviance.

### Outcome probabilities (validation 2024-25)

| Model | Log loss | Brier | RPS | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| Always home win (baseline) | 20.678 | 1.147 | 0.449 | 42.6% | 33.3% |
| Historical frequencies (baseline) | 1.077 | 0.652 | 0.232 | 42.6% | 33.3% |
| Logistic Regression (C=0.01) | 0.990 | 0.590 | 0.201 | 54.3% | 47.0% |
| Random Forest (min_samples_leaf=50) | 0.999 | 0.597 | 0.205 | 52.9% | 45.7% |
| XGBoost (max_depth=2) | 0.996 | 0.595 | 0.204 | 52.4% | 45.3% |
| **Poisson goals model → score matrix** | **0.984** | **0.586** | **0.200** | 53.6% | 46.3% |

Paired bootstrap on validation matches (2,000 resamples, 95% interval of the log-loss difference):
- Logistic Regression vs frequency baseline: [−0.114, −0.060]. A clear improvement.
- Poisson goals model vs Logistic Regression: [−0.0115, −0.0002]. A small but consistent improvement.
- XGBoost vs Logistic Regression: [−0.003, +0.016]. No evidence that XGBoost is better.

**Decisions** (made before looking at the test set):
- The Poisson goals model is the primary source of outcome probabilities, so expected goals, scorelines and probabilities
  all come from one consistent model.
- Logistic Regression is the selected classifier and will be reported alongside it.

### Expected goals (validation 2024-25)

| Model | Home MAE | Home RMSE | Away MAE | Away RMSE | Mean Poisson deviance | Exact score hit rate |
|---|---|---|---|---|---|---|
| Mean goals (baseline) | 1.022 | 1.260 | 0.878 | 1.144 | 1.171 | 13.4% (always 1-1) |
| **Poisson regression (alpha=0.001)** | **0.925** | **1.168** | **0.830** | **1.072** | **1.039** | 12.9% |
| Gradient boosting, Poisson loss (max_depth=2) | 0.937 | 1.181 | 0.836 | 1.081 | 1.053 | 12.0% |

**Score prediction.** Two Poisson regressions predict expected goals λ_home and λ_away. Assuming independent Poisson
goal counts, `P(i, j) = Poisson(i; λ_home) · Poisson(j; λ_away)` gives a matrix of scoreline probabilities up to 10–10.
The most likely score is that matrix's largest cell. It isn't rounded expected goals: on validation the two differ in 70% of matches.
Assumptions and limitations: goals are treated as independent and as arriving at a constant rate, and variance is assumed to equal the mean
(the data is slightly overdispersed). As a result, the model slightly underestimates draws (23.1% predicted vs 25.0% actual).

### What the validation results mean

- The models clearly beat simple baselines, but the gains are modest. **Football results are noisy**, and even a good model
  is wrong about half the time.
- **Draws are never the single most likely outcome** (draw recall 0). The models assign draws a realistic *average* probability
  (0.24 vs 0.25 actual), but they can't identify which particular matches will be draws.
- **Exact scores are close to unpredictable.** The most likely score has only ~12% probability on average.
- **Home advantage drifts over time.** In 2024-25 the models overestimated home wins (predicted ~45% vs 42.6% actual).

Details, calibration plots and the confusion matrix: [`notebooks/03_model_experiments.ipynb`](notebooks/03_model_experiments.ipynb).

## Final test evaluation (2025-26)

```bash
python -m src.final_evaluation
```

Protocol, fixed in advance:
1. Hyperparameters selected on validation are reused unchanged.
2. Each model is refitted on train + validation (7,600 matches, 2015-08-08 – 2025-05-25).
3. Each model is evaluated **once** on the 2025-26 season (760 matches).

The script also saves the final models (`models/final_goals.joblib`, `models/final_classifier.joblib`) that the CLI uses.

| Model | Log loss | Brier | RPS | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| Historical frequencies (baseline) | 1.066 | 0.644 | 0.226 | 45.8% | 33.3% |
| **Poisson goals model (primary)** | **1.015** | **0.607** | **0.208** | 50.4% | 42.6% |
| Logistic Regression (selected classifier) | 1.018 | 0.608 | 0.209 | 50.5% | 42.5% |
| Random Forest | 1.012 | 0.605 | 0.207 | 50.7% | 42.6% |
| XGBoost | 1.015 | 0.607 | 0.208 | 49.7% | 41.9% |

| Goals model | Home MAE | Home RMSE | Away MAE | Away RMSE | Exact score hit rate |
|---|---|---|---|---|---|
| Mean goals (baseline) | 0.988 | 1.181 | 0.821 | 1.032 | 13.8% |
| **Poisson regression** | **0.905** | **1.113** | **0.804** | **1.019** | 14.0% |

Paired bootstrap on test matches (95% interval of the log-loss difference; negative = first model better):

| Comparison | Mean difference | 95% interval |
|---|---|---|
| Poisson goals model vs frequency baseline | −0.051 | [−0.074, −0.027] |
| Logistic Regression vs frequency baseline | −0.048 | [−0.072, −0.021] |
| Poisson goals model vs Logistic Regression | −0.003 | [−0.009, +0.002] |
| XGBoost vs Logistic Regression | −0.003 | [−0.012, +0.006] |

**Interpretation**
- Every learned model is clearly better than the baseline on unseen data.
- Differences *between* learned models are within noise. Random Forest has the best point estimate on test, but
  switching to it after seeing test results would turn the test set into a validation set. The pre-declared choice stays.
- The test season was harder than validation (log loss 1.015 vs 0.984). Scores vary noticeably between seasons, so a
  single season's number shouldn't be over-interpreted.
- La Liga was more predictable than the Premier League (log loss 0.989 vs 1.040).
- Calibration stayed reasonable: the average predicted shares were home 44.5% / draw 24.1% / away 31.5%, vs actual 45.8% / 25.9% / 28.3%. Expected
  goals averaged 1.51 / 1.20, vs actual 1.55 / 1.17. See `reports/figures/calibration_test.png`.
- Draw recall is again 0 (197 draws, none predicted as the single most likely outcome).

## Prediction interface

```bash
python -m src.predict --home "Arsenal" --away "Chelsea"
```

```bash
python -m src.predict --home "Real Madrid" --away "Barcelona" --date 2025-10-26
```

```bash
python -m src.predict --list-teams
```

The CLI shows:
- home / draw / away probabilities from the Poisson score matrix, with Logistic Regression's probabilities alongside;
- expected goals for each side;
- the five most likely exact scores with their probabilities.

Features are computed by the same code as for training. A test checks that a real match's CLI features equal its
training features exactly.

- **Without `--date`**: uses every match in the data, including the current season up to the last `update`, as if the
  match were played next. Run `python -m src.data_loader update` first for the latest results. Transfers, injuries
  and line-ups aren't included.
- **With `--date`**: a retrospective prediction using only matches before that date. If the fixture really happened,
  the actual result is printed. Dates up to 2025-05-25 are inside the final models' training period, and the CLI warns
  that such predictions are in-sample. Matches from 2025-26 and 2026-27 are genuinely out-of-sample.
- **Unsupported input** gives a clear error and exit code 2, never invented statistics. This covers unknown teams (with spelling
  suggestions, e.g. `Man Utd` → `Man United`), a team playing itself, and teams from different leagues. The CLI warns
  when a team's most recent match in the data is more than 180 days old (e.g. relegated teams).

## Running tests

```bash
python -m pytest -v
```

63 tests cover data loading and validation, chronological ordering, rolling features, target-leakage prevention
(including a check that the leakage test fails on a deliberately leaky implementation), missing-value handling,
probability shape and normalisation, score matrices, unknown teams, and model artifact loading. Tests that need
downloaded data or trained models are skipped if those files don't exist yet.

## Full reproduction

From a fresh clone, after the setup steps above:

```bash
python -m src.data_loader download
```
```bash
python -m src.data_loader prepare
```
```bash
python -m src.feature_engineering
```
```bash
python -m src.train_classifier
```
```bash
python -m src.train_goals_model
```
```bash
python -m src.final_evaluation
```
```bash
python -m pytest
```

This sequence was run end to end in a new folder with a new virtual environment, before the current season was added.
All tests at the time (60) passed and every
results file matched (see the note on Random Forest above).

## Known limitations

- **Data:** league results and shot counts only. No line-ups, injuries, transfers, player quality, cup or European
  matches (which also makes `rest_days` inaccurate), and no xG from shot locations.
- **Model:** independent Poisson goals slightly underestimate draws, and draws are never the most likely single outcome.
  Home advantage drifts between seasons, and the models adapt only slowly.
- **Team history:** promoted teams with no history get imputed values plus a "no history" flag, based on little evidence
  (~25 training matches). Rolling windows carry over the summer, ignoring squad changes. A team returning after years
  away mixes very old matches into its windows. For example, Hull's 20-match features in October 2026 combine 7 matches
  from 2026-27 with 13 from 2016-17.
- **Models are frozen in time:** they were trained on matches through May 2025. Updating the data refreshes features,
  not the models themselves, so they should be retrained when each season ends.
- **Evaluation:** one test season of 760 matches. Season-to-season variation is large (validation 0.984 vs test 1.015 log loss).
- **No betting-market comparison.** Nothing here shows the model is profitable or better than bookmakers' odds.

## Future improvements

- Elo-style or Dixon–Coles team ratings with time decay, which adapt faster to changes in team strength.
- A Dixon–Coles correction for low scores (0-0, 1-1, 1-0, 0-1) to fix draw underestimation.
- Rolling-origin evaluation over several seasons instead of a single test season.
- Closing betting odds as a benchmark (already in the raw files), with a separate, careful evaluation.
- Down-weighting or ignoring matches older than ~1 year in rolling windows, for teams returning after long absences.
- Evaluating 2026-27 predictions once the season ends, as a second genuinely out-of-sample test.

## Roadmap

1. ✅ Data pipeline: download, validation, tests
2. ✅ Exploratory data analysis (`notebooks/01_data_exploration.ipynb`)
3. ✅ Leakage-free rolling features, chronological split, tests (`notebooks/02_feature_engineering.ipynb`)
4. ✅ Baselines, Logistic Regression, Random Forest, XGBoost; Poisson goals models and score matrix (validation only)
5. ✅ One-time evaluation on the untouched test season, plus the prediction CLI

## Disclaimer

The predictions are statistical estimates of uncertain events. They aren't guarantees, and this project
makes no claim of beating betting markets.
