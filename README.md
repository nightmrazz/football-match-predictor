# Football Match Outcome and Goals Predictor

A machine learning project that estimates, for a football match:

- home win / draw / away win probabilities
- expected goals for each team
- the most likely exact scoreline

It's built on real historical results (Premier League, La Liga and Serie A from 2014-15, plus the current 2026-27 season
for up-to-date predictions), with chronological validation, no information leakage, and honest reporting.

**Result in one paragraph.** On the 2025-26 test season (760 matches), the selected model (Poisson regression for goals
on form, shot and Elo-rating features → scoreline probability matrix) reaches a log loss of **1.007** vs **1.066** for a
baseline that predicts historical outcome frequencies. The 95% bootstrap interval of the improvement is [−0.084, −0.032].
It picks the winner in 51.2% of matches, vs 45.8% for "always home win". Logistic Regression, Random Forest and XGBoost
perform within noise of each other. Draws are never the single most likely outcome, and exact scores are right in only
~14% of matches. Adding Elo ratings improved log loss by about 0.01 on each of three seasons the models never trained on.

**Serie A was added in December 2026.** The paragraph above and most experiment sections below describe the
two-league project (Premier League + La Liga). Their decisions were made on those two leagues and are not repeated.
With Serie A the models are retrained on all three leagues. On the 2025-26 test season (1,140 matches), the Poisson
model's log loss is **1.007** (Premier League 1.038, La Liga 0.979, Serie A 1.005), against **1.075** for the
frequency baseline. The 95% interval of the improvement is [−0.089, −0.046], and the model picks the winner in 51.9%
of matches. The market is still better: early odds 0.987, a gap of +0.021 [+0.012, +0.030]. On the Premier League and
La Liga alone, the three-league model scores 1.009 against 1.007 for the two-league model. That difference is within
noise, which matches the earlier five-league experiment. Retraining also changed the selected Poisson
regularisation from alpha 0.1 to 0.01. The test season has now been used a third time, to report these numbers; no
decision was based on it.

**Try it online: https://nightmrazz.github.io/football-match-predictor/** — pick two teams and the prediction is
computed in your browser. The site is rebuilt every week from the latest results.

Or from the command line:

```bash
python -m src.predict --home "Arsenal" --away "Chelsea"
```

```text
Arsenal (home) vs Chelsea (away)
Based on league results through 2026-11-23, as if the match were played next.
Transfers, injuries and line-ups are not included. Run `python -m src.data_loader update` for the latest results.

Outcome probabilities (Poisson goals model)   [Logistic Regression for comparison]
  Arsenal win                   67.2%        [ 69.0%]
  Draw                          19.5%        [ 20.2%]
  Chelsea win                   13.3%        [ 10.7%]

Expected goals (average over many hypothetical replays, not a score):
  Arsenal                      2.09
  Chelsea                      0.81

Most likely exact scores:
  2-0   12.1%
  1-0   11.5%
  2-1    9.7%
  1-1    9.3%
  3-0    8.4%
  (Even the most likely score has only a 12% chance.)

Team strength (Elo rating; league average about 1500, home advantage worth 65 points):
  Arsenal                      1669
  Chelsea                      1466

Recent chance creation, last 5 matches (shot-based xG per match):
  Arsenal                      created 1.37, conceded 0.62
  Chelsea                      created 1.75, conceded 1.50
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
| Leagues | `E0` English Premier League, `SP1` Spanish La Liga, `I1` Italian Serie A (added December 2026) |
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
│   ├── experiment_features.py  # feature-set experiments: shots, shot-based xG, Elo (validation decides)
│   ├── experiment_improvements.py  # tuned Elo, season progress, Dixon-Coles (all rejected)
│   ├── experiment_leagues.py   # training on five leagues instead of two (rejected)
│   ├── api_football.py         # API-Football client: European fixtures, injuries, line-ups 2022-2024
│   ├── api_ninjas.py           # API Ninjas client: current-season European fixtures
│   ├── experiment_europe.py    # European fixture congestion (rejected)
│   ├── experiment_ensemble.py  # average of the four models (rejected)
│   ├── team_ratings.py         # time-decayed attack/defence ratings, leak-free
│   ├── experiment_ratings.py   # adding those ratings to the model (rejected)
│   ├── experiment_promoted.py  # promoted teams' second-division record (rejected)
│   ├── experiment_api_lineups.py  # injuries and line-ups 2022-2025 (waiting for the download)
│   ├── export_web.py           # exports team features + model coefficients for the website
│   ├── statsbomb.py            # downloads StatsBomb 2015/16 line-ups and shots (not redistributed)
│   ├── experiment_lineups.py   # line-up experiment on 2015/16
│   ├── benchmark_odds.py       # comparison with bookmaker probabilities (odds are never features)
│   ├── predict.py              # command-line prediction interface
│   └── journal.py              # prediction journal: log forecasts, score them after the matches
├── tests/            # one test file per module (test_data_loader.py, test_predict.py, ...)
├── site/             # website: index.html, styles.css, app.js (data/model.json is generated)
├── .github/workflows/site.yml  # weekly rebuild and deploy to GitHub Pages
├── models/           # trained artifacts (git-ignored)
├── reports/          # figures, result tables, prediction_journal.csv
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

This writes `data/processed/features.csv`: one row per match with identifiers, the split name, 40 pre-match features
(36 of them used by the models, chosen by the experiments below) and three targets.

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
| `xg_for_5`, `xg_against_5`, `xg_for_20`, `xg_against_20` | shot-based xG created / conceded per match, previous 5 and 20 matches | chance creation (see below) |
| `elo` | Elo rating before the match | overall team strength that adapts after every result |
| `shots_for_5`, `shots_against_5` | all shots, previous 5 matches | computed but not used: didn't help |

Rolling windows carry over between seasons, since a team's late-season form is informative for the next season's start.

**Elo ratings.** Every team in 2014-15 starts at 1500. After each match the winner takes rating points from the loser:
more for an unexpected result (expected score `1 / (1 + 10^((R_away − R_home − 65) / 400))`, so home advantage is worth
65 points), and more for a bigger margin. At a new season every rating moves 20% towards 1500, to allow for squad changes.
A promoted team, or one returning after time away, starts at the mean final rating of the previous season's bottom 3,
since promoted teams are usually about as weak as the relegated ones. This also means a team returning after years away
doesn't inherit a stale rating. The parameters (K=20, home 65, 20% regression) are standard values fixed in advance,
**not tuned**. A rating is recorded before the match updates it, so a match's result never enters its own feature, and the
leakage test covers it.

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

The warm-up season only supplies history for the rolling features and Elo ratings. It's excluded from training because
every team starts it with an empty history. Model selection uses validation only. The live season is never used for
training or evaluation decisions, only as recent history when predicting.

### Feature-set experiments

**Shot-based xG** is `a × shots on target + b × shots off target`, with `a` and `b` fitted on the warm-up season
(2014-15) only. The fit gives **0.312 goals per shot on target and 0 per shot off target**. That's expected rather than a
bug: every goal counts as a shot on target, so off-target shots never produce a goal in the same match. With match-level
totals, "shot-based xG" therefore reduces to a scaled shots-on-target count. Real xG needs the location and type of every shot.

```bash
python -m src.experiment_features
```

Decision rule, fixed before running: a feature set replaces the base one only if the primary model's validation log loss
improves **and** the 95% paired-bootstrap interval lies entirely below 0; among sets that pass, the lowest log loss wins.
Models and hyperparameters are held fixed during the comparison.

| Feature set (validation 2024-25) | Features | Log loss | Difference vs base | 95% interval |
|---|---|---|---|---|
| base (form, goals, shots on target, venue, rest) | 26 | 0.9842 | — | — |
| + all shots | 30 | 0.9840 | −0.0002 | [−0.0045, +0.0040] |
| + shot-based xG | 34 | 0.9808 | −0.0034 | [−0.0079, +0.0012] |
| + shots + xG | 38 | 0.9812 | −0.0030 | [−0.0085, +0.0023] |
| + Elo | 28 | 0.9737 | −0.0105 | [−0.0212, −0.0006] |
| **+ Elo + xG (selected)** | **36** | **0.9726** | **−0.0116** | **[−0.0225, −0.0008]** |

Shots and xG alone didn't pass. Elo did, and "Elo + xG" has the lowest log loss, so it was adopted. Almost all of the gain
comes from Elo: adding xG on top of Elo changes log loss by only about 0.001.

The gain held on seasons that played no part in the decision. Old (base) and new (Elo + xG) primary models, both refitted
on train + validation:

| Season | Base | Elo + xG | Difference | 95% interval |
|---|---|---|---|---|
| test 2025-26 (760 matches) | 1.0149 | 1.0073 | −0.0076 | [−0.0153, +0.0008] |
| live 2026-27 (239 matches, through 2026-11-23) | 1.0116 | 1.0019 | −0.0098 | [−0.0231, +0.0033] |

Each of these intervals just touches 0 on its own, but the same direction and size of gain on three separate seasons is
stronger evidence than any single interval.

### Tuned Elo, season progress and Dixon-Coles (all rejected)

Against the betting market the model loses most at the start of a season, and an independent Poisson
score matrix is known to underestimate low-scoring draws. Three fixes were tested with
`python -m src.experiment_improvements`. The design was fixed before the first run:

- **Tuning uses the train seasons only.** Models are fitted on 2015-16..2021-22 and scored on
  2022-23..2023-24. The validation season is not looked at while tuning.
- **Each candidate is judged once on validation 2024-25**, with the same rule as Elo: lower log loss and a 95%
  bootstrap interval entirely below 0.
- **Candidates are applied in order**, each on top of what was adopted before it.

| Candidate | What changes | Validation log loss (current 0.9729) | Difference [95% CI] | Aug-Sep difference |
|---|---|---|---|---|
| `elo_tuned` | Elo K / home advantage / carry from a 180-point grid: best 10 / 95 / 1.0 instead of 20 / 65 / 0.8 | 0.9762 | +0.0033 [-0.0008, +0.0074] | -0.0022 |
| `season_games` | + matches each team has played this season | 0.9733 | +0.0004 [-0.0003, +0.0011] | +0.0002 |
| `dixon_coles` | low-score correction, rho fitted on the inner hold-out: +0.006 | 0.9731 | +0.0002 [-0.0000, +0.0004] | +0.0007 |

**None was adopted.**

- **Tuned Elo.** The grid optimum improved the inner hold-out by only 0.002 and sits at the edge of the grid,
  a sign it is fitting noise. On validation it was worse overall. It was slightly better in August-September,
  but not by enough to matter.
- **Dixon-Coles.** The fitted rho is close to 0: given the model's expected goals, there are no extra 0-0 / 1-1
  results to correct.
- **Draws.** Validation 2024-25 had 25.0% draws against 22.8% predicted. On the inner hold-out the gap is only
  0.6 points (24.0% vs 23.4%), and the draw rate moves between 22.8% and 26.2% from season to season. So the
  validation shortfall looks like that season's variation, not a systematic bias.

### Five leagues instead of two (rejected)

More training data could estimate the coefficients (how much form, Elo and xG matter) more precisely. So
`python -m src.experiment_leagues` adds 12,469 matches from the Bundesliga, Serie A and Ligue 1, same source,
2014-15 to 2025-26. Predictions are still only for the Premier League and La Liga: the extra leagues are used for
fitting and never scored.

- **Storage.** The extra files go to `data/external/football-data/` (git-ignored).
- **Features.** They are built by the same code on all five leagues. Elo is per league and rolling statistics are
  per team, so the script checks that the Premier League / La Liga features are identical to the current ones.
- **Variant choice.** On the train seasons only (fitted on 2015-16..2021-22, scored on 2022-23..2023-24),
  `five_leagues` and `five_leagues_ids` (plus one indicator per league, as leagues differ in goals per game) were
  compared. The better one was then judged once on validation with the usual rule.

| Stage | Two leagues (current) | Five leagues | Five leagues + league indicators |
|---|---|---|---|
| Inner hold-out 2022-24, 1,520 matches | 0.9654 | 0.9643 | **0.9642** (goes forward) |
| Validation 2024-25, 760 matches | 0.9729 | | 0.9733: +0.0004 [-0.0022, +0.0029] |

**Not adopted.** The small inner gain (0.001) vanished on validation, for both the Premier League
(0.9716 → 0.9717) and La Liga (0.9741 → 0.9748). For information only: on the current season (239 matches) the
five-league model was better by 0.0045, but the interval [-0.0094, +0.0004] includes 0, and this season plays no
part in decisions.

The conclusion of the last two experiments: with about 7,000 training matches the 36 coefficients are already
well estimated. The model is limited by what its features can see, not by the amount of data.

### Promoted teams' second-division record (three leagues, rejected)

A newly promoted team often has no recent matches in the league data, so its form features are missing (filled
with the median, which treats it as an average team) or years old. `python -m src.experiment_promoted` downloads
the second divisions: Championship, Segunda and Serie B, 17,547 matches from the same source, git-ignored. It then
adds three features per team, taken from the **previous** season only:

- **promoted:** 1 if the team did not play in this league last season;
- **points per game** in the second division last season, relative to that division's average;
- **goal difference per game** there.

The last two are 0 for teams that were not promoted. All 108 promoted team-seasons were found in the
second-division data.

| Validation 2024-25 (1,140 matches) | Current | + promoted record |
|---|---|---|
| All matches | 0.9750 | 0.9741: −0.0009 [−0.0028, +0.0009] |
| Matches with a promoted team (324) | 0.9007 | 0.8995 |
| August-September (200) | 0.9819 | 0.9831 |

**Not adopted**, because the interval includes 0. The current season also points slightly in favour
(−0.0011 [−0.0042, +0.0019], for information only). Both effects are small and not proven. Against expectations,
early-season matches got slightly worse, so the model's August-September weakness is not mainly about promoted
teams. More likely it comes from summer transfers, which no free data source covers.

### Time-decayed attack/defence ratings (three leagues, rejected)

Rolling averages treat every opponent alike: three goals against the champions count the same as three against
the bottom side. `src/team_ratings.py` estimates Dixon-Coles style ratings instead. For each league and calendar
week, it fits a weighted Poisson model:

    log E[goals] = mu + home + attack(team) - defence(opponent)

The fit uses only matches played **before that week starts**. Recent matches weigh more:
weight = exp(-0.0019 × age in days), so a year-old match counts about half. The decay is the value reported by
Dixon & Coles (1997) and was fixed in advance. A small ridge penalty pulls teams with little data towards the
league average. `tests/test_team_ratings.py` checks the leakage guarantee: an absurd result changes ratings only
in later weeks, never in its own week or earlier.

`python -m src.experiment_ratings` adds `dc_attack` and `dc_defence` of both teams to the 36 current features
(same model and alpha) and judges the result once on validation 2024-25 (1,140 matches, three leagues):

| | Log loss | Accuracy |
|---|---|---|
| Current 36 features | 0.9750 | 52.8% |
| + team ratings | 0.9752 | 52.6% |
| Difference [95% CI] | +0.0002 [-0.0029, +0.0033] | |

**Not adopted.** By league: Premier League 0.9702 → 0.9726, La Liga 0.9745 → 0.9761, Serie A 0.9804 → 0.9770. For
information only, the current season improved by 0.0050, with an interval of [-0.0117, +0.0016] that includes 0.
Elo already measures strength while accounting for the opponent, and rolling form covers the rest, so the
ratings add nothing new. This is the eighth idea rejected by the same rule.

### Averaging the four models (rejected)

`python -m src.experiment_ensemble` averages the outcome probabilities of the Poisson goals model, Logistic
Regression, Random Forest and XGBoost. Each keeps the hyperparameters already chosen on validation, and all are
fitted on the train seasons. The primary variant gives the four models equal weights. Fitting the weights could
overfit the validation season, so they are not fitted. The usual rule then applies on validation 2024-25.

| Model (validation 2024-25, 760 matches) | Log loss | Difference vs Poisson [95% CI] |
|---|---|---|
| Poisson goals model (current) | 0.9729 | |
| Logistic Regression | 0.9778 | +0.0049 [-0.0016, +0.0115] |
| Random Forest | 0.9844 | +0.0115 [+0.0015, +0.0222] |
| XGBoost | 0.9797 | +0.0068 [-0.0031, +0.0171] |
| **Average of all four** (primary) | 0.9755 | +0.0026 [-0.0029, +0.0081] |
| Average of Poisson + Logistic Regression | 0.9743 | +0.0014 [-0.0019, +0.0046] |

**Not adopted.** No single model beat the Poisson model on validation, so averaging it with weaker models only
diluted it. The ranking of the models also changes from season to season. Random Forest was the best model on the
test season (1.002) and on the current season (0.987, for information only), but the worst on validation. Such
reversals mean the differences between the models are mostly noise, so the simplest well-calibrated model stays.

### European fixture congestion (API-Football, 2022/23-2024/25, rejected)

The model knows the days since a team's previous **league** match. It does not know that the team played in the
Champions League, Europa League or Conference League in between, or that it has such a match coming up and may
rotate. `python -m src.experiment_europe` tests two flags per team. Both are known weeks in advance:

- `europe_before`: a European match in the 4 days before kickoff;
- `europe_after`: one in the 4 days after.

European fixtures come from [API-Football](https://www.api-football.com). Its free plan covers seasons 2022-2024
only, at 100 requests a day. `python -m src.api_football download` stores the files in
`data/external/api_football/` (git-ignored), and the key is read from the `APISPORTS_KEY` environment variable. All
2,280 league fixtures were matched to the project's data: each API team maps to exactly one of our team names.

The design was fixed before the run and is the same as the line-up experiment:

- **Base prediction.** The Poisson model is refitted for each season on all earlier seasons only, so every base
  prediction is out-of-sample.
- **Adjustment.** Small per-side Poisson adjustment models are fitted on 2022/23 + 2023/24 and tested once on
  2024/25.

| Variant | Log loss 2024/25 (760 matches) | Difference vs recalibrated [95% CI] |
|---|---|---|
| `recalibrated` (base only) | 0.9747 | |
| `europe` (+ both flags, both teams) | 0.9786 | +0.0039 [+0.0002, +0.0079] |

**Not adopted. The flags made the predictions slightly worse.** For information: home teams that had played in Europe
in the previous 4 days scored 0.92 times the base model's expected goals (199 matches). A small effect may exist,
but four extra parameters fitted on 1,520 matches cost more than it gives.

**Context in the CLI.** `src.predict` still shows each team's last and next European match, labelled as not used
by the model. The current season's fixtures come from the free [API Ninjas](https://api-ninjas.com/api/football)
plan (`src/api_ninjas.py`, key in `API_NINJAS_KEY`). Team names are matched through an explicit alias table rather
than by resemblance, because resemblance pairs "Ath Madrid" with "Real Madrid".

**Line-ups and injuries (download in progress).** `src/experiment_api_lineups.py` repeats the StatsBomb line-up
test on recent seasons, with the validation season as the test. Its design was fixed before any data arrived.
Each team gets three features:

- **injured regulars:** players listed as missing who started at least 5 of the team's last 10 matches;
- **share of usual starts missing** from today's XI;
- **goalkeeper change.**

The free plan allows one line-up per request, so the 2,280 line-ups take about 25 days at 100 requests a day. The
script refuses to run until the download is complete, so the decision is made once, on the full data. Even if
line-ups help, live use would need a paid API-Football plan, because the free plan does not cover the current
season.

The download runs by itself in GitHub Actions (`.github/workflows/api-football-download.yml`, daily at 03:30 UTC).
The key comes from the repository secret `APISPORTS_KEY`. The files stay in the Actions cache, never in the
repository. Once all line-ups are in, the workflow runs the experiment and attaches its report to the run.
Don't run the download locally at the same time, because both use the same daily quota.

### Line-up experiment (StatsBomb Open Data, 2015/16)

<img src="https://raw.githubusercontent.com/hudl/open-data/master/img/SB%20-%20Icon%20Lockup%20-%20Colour%20positive.png" alt="StatsBomb" width="220">

Line-up data uses [StatsBomb Open Data](https://github.com/statsbomb/open-data), free for research under the StatsBomb
Public Data User Agreement. The data is downloaded by `python -m src.statsbomb` and is not redistributed in this
repository. 2015/16 is the only season where StatsBomb publishes every Premier League and La Liga match (760 matches)
with starting line-ups and shot-level xG.

```bash
python -m src.statsbomb
```
```bash
python -m src.experiment_lineups
```

**Question:** do starting line-ups add information beyond Elo, form and shots? The features describe *who is missing*,
relative to each team's own previous 10 matches, so they don't depend on who the players are:

| Feature | Meaning |
|---|---|
| `absent_xg_share` | share of the team's recent non-penalty xG produced by players not in today's starting XI |
| `absent_minutes_share` | share of the team's recent minutes played by those players |
| `gk_changed` | today's goalkeeper isn't the one who usually starts |

Only earlier matches and today's starting XI (announced about an hour before kickoff) are used.
`tests/test_experiment_lineups.py` checks this, including that a match's own shots never enter its features.

**Design, fixed before running.** The base prediction for each 2015/16 match comes from the project's current goals
model, refitted on all other train/validation seasons (so 2015/16 is out-of-sample for it). Small per-side Poisson
"adjustment" models are fitted on the first half of the season (330 matches) and tested on the second half (330). Each
variant is compared with a *recalibrated* base that uses only the base prediction, so any gain comes from the new features.
A variant counts as useful only if the 95% paired-bootstrap interval of the log-loss difference lies entirely below 0.

| Variant (test half, 330 matches) | Log loss | Difference vs recalibrated | 95% interval |
|---|---|---|---|
| base model, unadjusted | 0.9726 | — | — |
| recalibrated base | 0.9729 | — | — |
| + line-ups | 0.9745 | +0.0016 | [−0.020, +0.023] |
| + real StatsBomb xG form | 0.9726 | −0.0003 | [−0.003, +0.003] |
| + line-ups + real xG | 0.9768 | +0.0039 | [−0.018, +0.027] |

**Result: no measurable gain.** Neither line-ups nor real xG improved predictions on this season. With only 330 test
matches the intervals are wide, so a small real effect can't be ruled out, but a large one would have shown up.

**Exploratory, not a conclusion.** Fitting all line-up coefficients on every eligible match (outside the pre-declared
test) shows the expected directions: missing scorers lower a team's goals, missing opposition scorers raise them, with
both effects small and within noise. One effect stood out: when the **opponent fields a backup goalkeeper**, a team
scored about 21% more (z ≈ 3.0). Since it came from looking at six coefficients after the fact, it's a hypothesis to test
on other seasons rather than a finding.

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

### Outcome probabilities (validation 2024-25, current 36-feature set)

| Model | Log loss | Brier | RPS | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| Always home win (baseline) | 20.678 | 1.147 | 0.449 | 42.6% | 33.3% |
| Historical frequencies (baseline) | 1.077 | 0.652 | 0.232 | 42.6% | 33.3% |
| Logistic Regression (C=0.01) | 0.978 | 0.582 | 0.197 | 54.1% | 47.0% |
| Random Forest (min_samples_leaf=50) | 0.984 | 0.587 | 0.200 | 53.8% | 46.7% |
| XGBoost (max_depth=2) | 0.980 | 0.585 | 0.199 | 52.8% | 45.8% |
| **Poisson goals model → score matrix** | **0.973** | **0.579** | **0.197** | 54.0% | 46.8% |

Paired bootstrap on validation matches (2,000 resamples, 95% interval of the log-loss difference):
- Logistic Regression vs frequency baseline: [−0.129, −0.070]. A clear improvement.
- Poisson goals model vs Logistic Regression: [−0.012, +0.002]. Slightly better, within noise.
- XGBoost vs Logistic Regression: [−0.009, +0.012]. No evidence that XGBoost is better.

**Decisions** (first made with the base features before the test set was ever used, and kept unchanged):
- The Poisson goals model is the primary source of outcome probabilities, so expected goals, scorelines and probabilities
  all come from one consistent model.
- Logistic Regression is the selected classifier and is reported alongside it.

### Expected goals (validation 2024-25)

| Model | Home MAE | Home RMSE | Away MAE | Away RMSE | Mean Poisson deviance | Exact score hit rate |
|---|---|---|---|---|---|---|
| Mean goals (baseline) | 1.022 | 1.260 | 0.878 | 1.144 | 1.171 | 13.4% (always 1-1) |
| **Poisson regression (alpha=0.1)** | **0.916** | **1.160** | **0.832** | **1.072** | **1.030** | 13.4% |
| Gradient boosting, Poisson loss | 0.925 | 1.169 | 0.825 | 1.068 | 1.031 | 13.3% |

**Score prediction.** Two Poisson regressions predict expected goals λ_home and λ_away. Assuming independent Poisson
goal counts, `P(i, j) = Poisson(i; λ_home) · Poisson(j; λ_away)` gives a matrix of scoreline probabilities up to 10–10.
The most likely score is that matrix's largest cell. It isn't rounded expected goals: on validation the two differ in 70% of matches.
Assumptions and limitations: goals are treated as independent and as arriving at a constant rate, and variance is assumed to equal the mean
(the data is slightly overdispersed). As a result, the model slightly underestimates draws (22.8% predicted vs 25.0% actual).

### What the validation results mean

- The models clearly beat simple baselines, but the gains are modest. **Football results are noisy**, and even a good model
  is wrong about half the time.
- **Draws are never the single most likely outcome** (draw recall 0). The models assign draws a realistic *average* probability
  (0.24 vs 0.25 actual), but they can't identify which particular matches will be draws.
- **Exact scores are close to unpredictable.** The most likely score has only ~12% probability on average.
- **Home advantage drifts over time.** In 2024-25 the models overestimated home wins (predicted ~45% vs 42.6% actual).

Details, calibration plots and the confusion matrix: [`notebooks/03_model_experiments.ipynb`](notebooks/03_model_experiments.ipynb).
The notebook documents the original 26-feature models; the tables above are for the current feature set.

## Final test evaluation (2025-26)

```bash
python -m src.final_evaluation
```

Protocol, fixed in advance:
1. Hyperparameters selected on validation are reused unchanged.
2. Each model is refitted on train + validation (7,600 matches, 2015-08-08 – 2025-05-25).
3. Each model is evaluated on the 2025-26 season (760 matches).

**Note on test use.** The test season was first used once with the original 26 features (primary model log loss 1.015).
Adding Elo ratings was decided on validation alone, then the test season was used a second time to report the result
below. So the test season is no longer completely untouched. The 2026-27 season, which played no part in any decision,
is the cleanest check and showed the same gain (table above).

The script also saves the final models (`models/final_goals.joblib`, `models/final_classifier.joblib`) that the CLI uses.

The tables below are for the two-league project. The three-league numbers (with Serie A) are in the note at the top
of this README.

| Model | Log loss | Brier | RPS | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| Historical frequencies (baseline) | 1.066 | 0.644 | 0.226 | 45.8% | 33.3% |
| **Poisson goals model (primary)** | **1.007** | **0.603** | **0.206** | 51.2% | 43.8% |
| Logistic Regression (selected classifier) | 1.013 | 0.606 | 0.207 | 52.0% | 44.5% |
| Random Forest | 1.002 | 0.599 | 0.204 | 50.0% | 42.6% |
| XGBoost | 1.007 | 0.603 | 0.206 | 49.9% | 42.7% |

| Goals model | Home MAE | Home RMSE | Away MAE | Away RMSE | Exact score hit rate |
|---|---|---|---|---|---|
| Mean goals (baseline) | 0.988 | 1.181 | 0.821 | 1.032 | 13.8% |
| **Poisson regression** | **0.901** | **1.110** | **0.800** | **1.015** | 14.0% |

Paired bootstrap on test matches (95% interval of the log-loss difference; negative = first model better):

| Comparison | Mean difference | 95% interval |
|---|---|---|
| Poisson goals model vs frequency baseline | −0.059 | [−0.084, −0.032] |
| Logistic Regression vs frequency baseline | −0.053 | [−0.081, −0.023] |
| Poisson goals model vs Logistic Regression | −0.006 | [−0.012, +0.000] |
| XGBoost vs Logistic Regression | −0.006 | [−0.015, +0.004] |

**Interpretation**
- Every learned model is clearly better than the baseline on unseen data.
- Differences *between* learned models are within noise. Random Forest again has the best point estimate on test, but
  switching to it after seeing test results would turn the test set into a validation set. The pre-declared choice stays.
- The test season was harder than validation (log loss 1.007 vs 0.973). Scores vary noticeably between seasons, so a
  single season's number shouldn't be over-interpreted.
- La Liga was more predictable than the Premier League (log loss 0.978 vs 1.036).
- Calibration stayed reasonable: the average predicted shares were home 44.3% / draw 23.7% / away 31.9%, vs actual 45.8% / 25.9% / 28.3%. Expected
  goals averaged 1.51 / 1.21, vs actual 1.55 / 1.17. See `reports/figures/calibration_test.png`.
- Draw recall is again 0 (197 draws, none predicted as the single most likely outcome).

## Comparison with the betting market

```bash
python -m src.benchmark_odds
```

Betting odds are never model inputs. Here they serve only as a yardstick, because market prices are the strongest
public forecast there is. Market probabilities use the average odds across bookmakers from the raw football-data.co.uk
files, with the bookmaker's margin (6.1% on average) removed proportionally:
- **early odds** are collected a few days before the match, roughly when this model's prediction would be made;
- **closing odds** are taken just before kickoff, after line-ups and late news.

| Source | Test 2025-26 log loss | Accuracy | Current 2026-27 log loss | Accuracy |
|---|---|---|---|---|
| This model | 1.007 | 51.2% | 1.002 | 47.7% |
| Market, early odds | **0.990** | 52.0% | **0.969** | 52.3% |
| Market, closing odds | **0.988** | 52.0% | **0.963** | 52.7% |
| 50/50 blend of model and early market | 0.995 | 50.7% | 0.981 | 49.8% |

With Serie A (three leagues, retrained models), the test season gives: model 1.007, early market 0.987, closing
market 0.985. The model − early market gap is +0.021 [+0.012, +0.030]. The table above is for the two-league project.

Paired bootstrap, 95% intervals of the log-loss difference:

| Comparison | Test 2025-26 | Current 2026-27 |
|---|---|---|
| model − early market | +0.018 [+0.005, +0.030] | +0.033 [+0.012, +0.055] |
| model − closing market | +0.019 [+0.006, +0.032] | +0.039 [+0.018, +0.061] |
| blend − early market | +0.005 [−0.001, +0.011] | +0.013 [+0.002, +0.024] |

**What this shows**
- **The market is clearly better than the model** on both seasons. The model closes about three quarters of the gap
  between a naive baseline (1.066) and the market (0.990) on the test season.
- **The model adds nothing the market doesn't already know:** a fixed 50/50 blend (weight chosen in advance, not tuned)
  is no better than the market alone, and worse on the current season.
- **Closing odds are only slightly better than early odds** (−0.001 and −0.006, both within noise), so most of the
  market's edge is already there days before kickoff. It isn't mainly about last-minute line-up news.
- **The gap is largest at the start of a season:** in August–September the model trails the market by 0.035 log loss
  per match, vs 0.014 from October to May. The biggest disagreements are early-season matches involving teams whose
  squads changed over the summer. The market knows about transfers; the model only sees last season's results.

Nothing here suggests the model could profit from betting, and that isn't its purpose.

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

### Prediction journal

A few matches say almost nothing about a model: even a model that only gets half the outcomes right
picks 2 of 3 correctly about 40% of the time. So every prediction of a match that isn't in the data yet is
appended to `reports/prediction_journal.csv` (use `--no-log` to skip). After the results come in:

```bash
python -m src.data_loader update
python -m src.journal
```

The journal stores `data_through`, the last match date in the data used for the prediction. Each prediction is
matched to the first real fixture with the same home and away team **after** that date, so the match's own result
can't have been in the input. If a fixture was predicted several times, only the prediction with the most recent
data counts. Retrospective predictions (`--date` inside the data) are never logged.

For each match the report shows the probability the model gave to what actually happened, the same probability
from the early bookmaker odds (margin removed), whether the most likely outcome came true, and log loss / RPS.
Below 20 matches it says the differences are mostly luck. From 20 matches on it adds a 95% bootstrap interval
for the log loss. Rows marked `backfill` were written after the matches from predictions made before them,
with the same data (`data_through` shows the date). The weekly update script (`scripts/update.ps1`) also writes
the journal report to `reports/update.log`.

**Predictions made on the website.** The site has no server, so it can't write to this file. Instead, under each
prediction there is a **Сохранить в журнал** button, which keeps the prediction in that browser (localStorage). The
**Мой журнал** panel lists saved predictions. After each weekly rebuild it fills in the results from this season's
matches exported with the model. A prediction is matched to the first fixture with the same home and away team
played after the data it was made with, the same rule as here. **Скачать CSV** exports them in this journal's
format, and

```bash
python -m src.journal --import site_journal.csv
```

adds them here with `source = site`, skipping rows already imported, so they also get the bookmaker comparison.

**Automatic save to GitHub (optional).** In **Мой журнал** the owner can paste a GitHub fine-grained token, limited to
this repository with *Contents: Read and write* and preferably with an expiry date. From then on every
**Сохранить в журнал** also appends the prediction to `reports/site_predictions.csv` in the repository, as one small
commit. Predictions saved before connecting are sent in one commit. `python -m src.journal` reads that file together
with the main journal and counts any prediction found in both only once. Run `git pull` first to fetch it.

- **Where the token lives.** It stays in that browser's localStorage and is sent only to `api.github.com`; it is not in
  the site's code. Visitors without a token save only in their own browser, as before.
- **No rebuild.** Commits that touch only this file don't trigger the site rebuild (`paths-ignore` in `site.yml`).
- **Failures.** If GitHub rejects the token or the network fails, the prediction stays in the browser, marked "☁ …",
  and is sent with the next save.

**Upcoming fixtures and provisional results (API Ninjas).** If the repository secret `API_NINJAS_KEY` is set, the
site build also exports two things from the free API Ninjas plan. The key is used only at build time and never
reaches the browser:

- **Fixtures.** The next 7 days of fixtures of the three leagues. The page lists them as **Матчи тура** with the
  model's probabilities and most likely score. Tapping a fixture opens its full prediction. **Сохранить** stores
  one match, and **Сохранить весь тур** stores all of them (or the selected league) in one go.
- **Provisional results.** Final scores of matches played after the football-data.co.uk data ends. The journal uses
  them right away, marked **предв.**, until football-data.co.uk publishes the match. `python -m src.journal` does
  the same (marked `*`), but the bookmaker comparison waits for football-data.co.uk.

API Ninjas team names are mapped to football-data names through an explicit alias table; unmapped matches are
dropped, not guessed. The site is now rebuilt daily at 22:30 UTC, so the day's results appear the same evening.

## Website

**https://nightmrazz.github.io/football-match-predictor/**

The site makes the same predictions as the CLI, computed in the browser. The primary model is a Poisson regression
(median imputation → standardisation → `exp(intercept + coef · x)` per side), so its parameters fit in a 16 KB JSON file.
Every feature belongs to one team, never to the pairing, so the export stores two vectors per team (playing at home,
playing away), and the page combines any two of them and builds the score matrix.

```bash
python -m src.export_web
```

**Match overview.** Under each prediction the site shows an overview of the match:

- **A verdict in words.** It says who is the favourite and by how much, the chance of an upset, how many goals to
  expect (over 2.5, both teams to score) and the factor that moves the prediction most.
- **Why the model thinks so.** The features are grouped into factors: Elo, points, attack, defence, rest and league
  experience. For each factor, both teams' values are replaced with the training average, and the page shows how much
  the gap P(home win) − P(away win) changes. Home advantage is that gap for two average teams. The effects are
  read from the model itself, so they can differ from intuition. For example, Elo can matter little when both teams
  are strong, because the other factors already carry the same information.
- **Head-to-head.** The last five league meetings since 2014-15. These are for reference only: the model does
  not use them.

`web_explain` in `src/export_web.py` is the Python mirror of the factor calculation. The head-to-head lists add
about 70 KB to the exported JSON.

`tests/test_export_web.py` checks that predictions computed from the exported JSON equal the CLI's (to 1e-5). Locally,
serve the folder with `python -m http.server --directory site` and open http://localhost:8000.

**Daily updates in the cloud.** `.github/workflows/site.yml` runs every day at 22:30 UTC (and on every push to
`main`). It downloads fresh results, rebuilds features, retrains the models, runs all tests, exports the model and
deploys the site to GitHub Pages. A failed test stops the deploy, so the live site keeps its last good version. Raw data
is downloaded during the build and never committed. The site only offers "as if played next" predictions; retrospective
predictions for a past date (`--date`) stay in the CLI.

## Running tests

```bash
python -m pytest -v
```

114 tests cover data loading and validation, chronological ordering, rolling features, target-leakage prevention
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
  away mixes very old matches into its rolling windows. For example, Hull's 20-match features in October 2026 combine
  7 matches from 2026-27 with 13 from 2016-17. Its Elo rating doesn't have this problem: returning teams restart at a
  promoted-team rating.
- **Models are frozen in time:** they were trained on matches through May 2025. Updating the data refreshes features,
  not the models themselves, so they should be retrained when each season ends.
- **Evaluation:** one test season (760 matches for two leagues, 1,140 with Serie A), now used three times, to
  report results, never to choose (see the note on test use). Season-to-season variation
  is large (validation 0.973 vs test 1.007 log loss).
- **Weaker than the betting market** (see the comparison above), especially at the start of a season.

## Future improvements

- Tuning the Elo parameters (K, home advantage, season regression) with rolling-origin evaluation rather than one validation season.
- A Dixon–Coles correction for low scores (0-0, 1-1, 1-0, 0-1) to fix draw underestimation.
- Rolling-origin evaluation over several seasons instead of a single test season.
- Faster adaptation at the start of a season (e.g. stronger Elo regression for teams with big summer squad changes), where the gap to the market is largest.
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
