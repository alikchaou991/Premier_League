# Football Match Outcome Prediction (Premier League)

A classical machine learning project (no deep learning) that predicts the result of English Premier League matches (**Home win / Draw / Away win**) and benchmarks the models against **bookmaker odds**.

> **Core question:** Can a carefully built, leakage-free ML pipeline produce probabilities as good as the betting market’s, and if not, why not?

---

## 1. Project Overview

| Item | Description |
|---|---|
| **Task** | Multiclass classification (H / D / A) |
| **Domain** | Sports analytics and betting markets |
| **Scope** | Classical ML only: logistic regression, gradient boosting (LightGBM), calibration, tuning |
| **Data source** | [football-data.co.uk](https://www.football-data.co.uk/englandm.php), Premier League (`E0`), seasons 2014/15 to 2024/25 |
| **Size** | About 4,100 matches (380 per season) |
| **Primary metric** | Log loss (probability quality), supported by Brier score and Ranked Probability Score |
| **Key baseline** | Bookmaker implied probabilities (margin removed) |

Because football results are very noisy, the goal is **well-calibrated probabilities** and an honest analysis of predictability limits, not just raw accuracy.

---

## 2. Objectives

1. Build leakage-safe features: Elo ratings, rolling team form, rest days.
2. Train and tune classical models with **time-aware (walk-forward) validation**.
3. Evaluate with proper **probabilistic scoring rules**, not accuracy alone.
4. Calibrate model probabilities and check reliability curves.
5. Compare against bookmaker odds and test whether the model finds any “value”.
6. Interpret the model (SHAP) and analyze errors (especially draws).

---

## 3. Dataset

### 3.1 Download

One CSV per season:

```
https://www.football-data.co.uk/mmz4281/<season>/E0.csv
# examples: 1415, 1516, ..., 2425
```

Notes file with column definitions: https://www.football-data.co.uk/notes.txt

Files are cached locally in `data/` as `E0_<season>.csv`.

### 3.2 Column dictionary

Which columns exist **varies by season**. Check `df.columns` after loading. The full dictionary follows.

**Match results**

| Column | Meaning |
|---|---|
| `Div` | League division (`E0` = Premier League) |
| `Date` | Match date (dd/mm/yy or dd/mm/yyyy) |
| `Time` | Kick-off time |
| `HomeTeam`, `AwayTeam` | Team names |
| `FTHG` (`HG`) | Full-time home goals |
| `FTAG` (`AG`) | Full-time away goals |
| `FTR` (`Res`) | Full-time result: H, D, or A (**target**) |
| `HTHG`, `HTAG` | Half-time home / away goals |
| `HTR` | Half-time result |

**Match statistics (where available)**

| Column | Meaning |
|---|---|
| `Attendance` | Crowd attendance |
| `Referee` | Match referee |
| `HS`, `AS` | Home / away shots |
| `HST`, `AST` | Home / away shots on target |
| `HHW`, `AHW` | Hit woodwork |
| `HC`, `AC` | Corners |
| `HF`, `AF` | Fouls committed |
| `HFKC`, `AFKC` | Free kicks conceded |
| `HO`, `AO` | Offsides |
| `HY`, `AY` | Yellow cards |
| `HR`, `AR` | Red cards |
| `HBP`, `ABP` | Booking points (10 = yellow, 25 = red) |

**Match odds (1X2)**: pattern `<code>H`, `<code>D`, `<code>A` (home / draw / away)

| Code | Bookmaker | Code | Bookmaker |
|---|---|---|---|
| `B365` | Bet365 | `SO` | Sporting Odds |
| `BS` | Blue Square | `SB` | Sportingbet |
| `BW` | Bet&Win | `SJ` | Stan James |
| `GB` | Gamebookers | `SY` | Stanleybet |
| `IW` | Interwetten | `VC` | VC Bet |
| `LB` | Ladbrokes | `WH` | William Hill |
| `PS` / `P` | Pinnacle | | |

Aggregates: `Bb1X2`, `BbMx{H,D,A}`, `BbAv{H,D,A}` (BetBrain count, max, average); `Max{H,D,A}`, `Avg{H,D,A}` (Oddsportal max, average).

**Total goals (over/under 2.5)**: `BbOU`, `BbMx>2.5`, `BbMx<2.5`, `BbAv>2.5`, `BbAv<2.5`, `GB>2.5`, `GB<2.5`, `B365>2.5`, `B365<2.5`, `P>2.5`, `P<2.5`, `Max>2.5`, `Max<2.5`, `Avg>2.5`, `Avg<2.5`

**Asian handicap**: `BbAH`, `BbAHh`, `AHh`, `BbMxAHH`, `BbMxAHA`, `BbAvAHH`, `BbAvAHA`, `GBAHH`, `GBAHA`, `GBAH`, `LBAHH`, `LBAHA`, `LBAH`, `B365AHH`, `B365AHA`, `B365AH`, `PAHH`, `PAHA`, `MaxAHH`, `MaxAHA`, `AvgAHH`, `AvgAHA`

**Closing odds**: any odds column above with a `C` added after the bookmaker code (e.g. `B365CH`, `PSCH`, `AvgCH`, `MaxC>2.5`). These are the last odds before kick-off.

**Added by this project**: `Season` (from the file name).

### 3.3 Data caveats

- Plain odds columns are collected Friday afternoons (weekend games) and Tuesday afternoons (midweek games). They are **not** closing odds.
- Same-match statistics (goals, shots, cards, and so on) are **post-match information** and must never be used as features for that match. Only lagged and rolling versions are allowed.
- Odds are not probabilities: `1/H + 1/D + 1/A` is greater than 1 because of the bookmaker margin (overround).
- Older bookmakers (Blue Square, Gamebookers, Stan James, and others) are discontinued and only exist in early seasons.

---

## 4. Methodology Roadmap

| Step | Topic | Output |
|---|---|---|
| 1 | Load and cache data | Combined dataframe, schema and missing-value report |
| 2 | EDA | Class balance, home advantage by season, goals distribution, bookmaker margin |
| 3 | Elo ratings | Pre-match `elo_home`, `elo_away`, `elo_diff` (updated after every match, regressed to the mean between seasons) |
| 4 | Rolling features | Last-N form (points, goals for/against, shots, shots on target), rest days, all built with `shift(1)` |
| 5 | Time-aware split | Burn-in season, fit set, calibration season, test seasons |
| 6 | Baselines | Class prior, bookmaker implied probabilities |
| 7 | Models | Multinomial logistic regression, LightGBM (tuned with Optuna) |
| 8 | Calibration | Vector scaling on a held-out season, reliability plots |
| 9 | Market comparison | Model vs bookmaker, plus a model that uses market probabilities as features |
| 10 | Value-bet simulation | Flat-stake ROI vs edge threshold, with bootstrap confidence interval |
| 11 | Interpretation | SHAP feature importance |
| 12 | Error analysis | Draw prediction, confusion matrix, per-team performance |
| 13 | Conclusions | Findings and limitations |

### Validation design

```
|burn-in| ------ FIT (tuned with walk-forward folds) ------ |CALIB| --- TEST ---|
season 1    seasons 2 to 8                                    season 9   seasons 10 to 11
```

- **Burn-in:** the first season is dropped from modeling because Elo and rolling features are uninformed.
- **Walk-forward CV:** hyperparameters are tuned by training on past seasons and validating on the next one, never the reverse.
- **Calibration season:** held out so calibration is not fit on training data.
- **Test seasons:** touched only once for final reporting.

---

## 5. Evaluation Metrics

| Metric | Why |
|---|---|
| **Log loss** | Main metric; penalizes confident wrong probabilities |
| **Brier score** (multiclass) | Squared error of probabilities |
| **Ranked Probability Score (RPS)** | Respects the ordering H > D > A; standard in football forecasting |
| **Accuracy** | Reported for intuition only |
| **Reliability curves** | Checks whether predicted probabilities match observed frequencies |
| **ROI** | Only for the value-bet experiment, with confidence intervals |

---

## 6. Setup

### Requirements

```
python >= 3.10
pandas
numpy
scikit-learn
lightgbm
optuna
shap
matplotlib
jupyter
```

### Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn lightgbm optuna shap matplotlib jupyter
```

### Run

```bash
jupyter notebook
```

On the first run, the notebook downloads all season CSVs into `data/`. If a download fails, save the files manually from the website as `data/E0_1415.csv`, `data/E0_1516.csv`, and so on.

---

## 7. Suggested Repository Structure

```
.
├── README.md
├── data/                  # cached CSVs (E0_1415.csv ... E0_2425.csv)
├── football_prediction.ipynb
└── figures/               # exported plots (optional)
```

---

## 8. Results

*To be completed after running the experiments.*

| Model | Log loss | Brier | RPS | Accuracy |
|---|---|---|---|---|
| Class prior | | | | |
| Bookmaker (normalized) | | | | |
| Logistic regression | | | | |
| LightGBM (tuned) | | | | |
| LightGBM (calibrated) | | | | |
| LightGBM + market features | | | | |

**Key findings:** *(fill in)*

---

## 9. Limitations and Honest Notes

- Football outcomes carry a large random component. Modest improvements over baselines are the realistic expectation.
- Beating bookmaker odds out of sample is very hard. A model that matches the market is a good result, and the analysis of why is part of the project’s value.
- Draws are intrinsically difficult to predict. Expect the model to rarely favor them.
- Value-bet results over about two seasons are statistically noisy, so always report confidence intervals.
- Results are specific to the Premier League and the chosen period.

---

## 10. Data Source and Licence

Match results and odds are from [football-data.co.uk](https://www.football-data.co.uk/). The site states no explicit licence for its data, so download it from the source rather than redistributing the raw files. See the site’s `notes.txt` for the data source acknowledgements.
