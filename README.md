# What the Freeze-Frame Adds: an open, calibrated xG model

**Aayeshasiddiqua Shaikh** · COMP 5118: Trends in Big Data Management · Carleton University, Fall 2026

Paper: [`report/final_report.pdf`](report/final_report.pdf) (ACM `sigconf`, 15 pages)

**Research question:** What do player positions at the moment of a shot add to an expected goals (xG) model, and does that benefit carry over to competitions the model has never seen?

> **Short answer:** Knowing where the goalkeeper and defenders stand when a shot is taken (the StatsBomb *freeze-frame*) improves an xG model far more than passing, rebound or match information. With those positions, a simple open model trained only on free data performs about as well as StatsBomb's own commercial xG on five men's tournaments it never saw. Its probabilities are also realistic overall: it predicted about 543 goals, and 533 were scored.

![Model error (log loss) for feature sets A to D, on the training leagues and on the unseen tournaments](figures/fig_ablation.png)

*Model error (log loss, lower is better) as more information is added. The big drop from A to B comes from adding player positions. Adding passing (C) helps only a little, and rebound and match context (D) do not help. The green dashed line is StatsBomb's own xG.*

---

## What this project does

An xG model gives every shot a probability of becoming a goal. This project builds one from [StatsBomb Open Data](https://github.com/statsbomb/open-data) and asks:

1. **What do freeze-frame features add** compared with the usual shot location, angle and shot type?
2. **Does the benefit hold on competitions the model has never seen?**
3. **Can the probabilities be trusted (calibration)?**

The model is for men's football. Two models are compared: logistic regression (LR) and gradient boosting (GB).

## What this project covers

| Part of the project | Where it is |
|---|---|
| Train on the StatsBomb open corpus | 52,669 non-penalty shots from 2,124 matches (training: 37,487 shots, 1,517 matches) |
| Location, body part, technique, pressure flags, freeze-frames (goalkeeper, defenders in the shooting cone) | 41 features in 5 groups, Section 4 of the paper |
| Regularised logistic baseline + gradient boosting | `lr_*` and `gb_*` models, feature sets A to D |
| Explicit calibration (Platt / isotonic) | fitted on a held-aside development fold, before and after reported |
| Log loss, Brier, calibration curves on held-out competitions | five unseen men's tournaments, plus WC 2018, ISL and women's tournaments |
| Direct comparison with `statsbomb_xg` | every table and figure, with paired bootstrap intervals |
| Released model + report | `models/` and `report/final_report.pdf` |
| **Stretch goal:** how much freeze-frame features improve calibration | total-xG error on unseen tournaments falls from about 10% to about 2% |
| Working norms: independence hygiene and latency honesty | sections below and in the paper |

## Headline results

All numbers are on the **held-out men's tournaments**: 250 matches, 5,870 shots and 533 goals that were never used for training or tuning. For log loss, lower is better.

| Model | Log loss | ROC-AUC |
|---|---|---|
| Base rate (same xG for every shot) | 0.3045 | 0.500 |
| LR, distance + angle only | 0.2769 | 0.730 |
| LR A: basic shot features | 0.2576 | 0.780 |
| **LR B: + freeze-frame** | **0.2464** | **0.805** |
| LR D: all 41 features | 0.2457 | 0.806 |
| GB A: basic shot features | 0.2553 | 0.783 |
| **GB B: + freeze-frame** | **0.2452** | **0.806** |
| GB D: all 41 features | 0.2448 | 0.806 |
| StatsBomb xG (commercial) | 0.2461 | 0.801 |

The main conclusions, with 95% intervals from a paired bootstrap over matches:

- **Freeze-frame features are the big gain:** −0.0112 for LR (−0.0153 to −0.0067) and −0.0102 for GB (−0.0142 to −0.0059). The gain appears in all 13 evaluation sets.
- **Passing context helps a little. Rebound and match context don't help.**
- **GB is not better than LR:** −0.0009 (−0.0041 to 0.0022).
- **Comparable to StatsBomb's xG:** GB D minus StatsBomb is −0.0013 (−0.0048 to 0.0023).
- **Calibrated:** 542.6 xG for 533 actual goals. Platt and isotonic calibration don't improve it further.
- **Coordinate precision matters:** rounding coordinates to whole numbers, as in the World Cup 2018 data, removes about 40% of the freeze-frame gain.
- **Transfer:** the model works well on women's tournaments. In the Indian Super League, 16% more goals were scored than predicted.

<p align="center"><img src="figures/fig_xg_examples.png" width="90%"><br><em>Three real test shots. On the right, the goal is open: the full model gives 0.66, the basic model only 0.39.</em></p>

---

## Try it on your own computer

### What you need
- Python 3.12 or newer (the paper used 3.14)
- An internet connection: the first run downloads about 2,100 match files from StatsBomb's GitHub
- About 15–20 minutes and 1 GB of free disk space

### Step 1: Get the code
```bash
git clone https://github.com/aayeshapathan/xg-project.git
cd xg-project
```
Or download the ZIP from GitHub (green **Code** button, then **Download ZIP**) and open a terminal in the folder.

### Step 2: Create an environment and install the libraries
macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Windows:
```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Check that everything works (about 1 minute)
```bash
pytest                      # should say: 17 passed
python xg_model.py --quick  # tiny run on 12 matches per split, to check the whole pipeline
```
The numbers from `--quick` are meaningless; it only checks that nothing crashes. The full run below cleans up after it automatically.

### Step 4: Run the full project (about 15–20 minutes)
```bash
python xg_model.py
```
It runs six stages and prints progress:

| Stage | What it does | Time |
|---|---|---|
| `extract` | downloads 2,124 matches, one row per shot | about 2–3 min |
| `features` | cleans the shots and builds the 41 features | under 1 min |
| `train` | tunes and trains every model on the development data | about 10 min |
| `evaluate` | test results, bootstrap intervals, calibration, rounding check | about 1 min |
| `latency` | times one prediction and builds the quality-vs-latency curve | under 1 min |
| `figures` | draws the figures | under 1 min |

If it stops, run the same command again; finished stages are reused. To run one stage: `python xg_model.py --stage evaluate`.

### Step 5: Check your results match the paper
After the run, these values should match the paper exactly, because the seed is fixed:

| Check | File | Expected |
|---|---|---|
| Shots extracted | terminal output | `extracted 53632 shots from 2124 matches` |
| Training shots | `results/split_summary.csv` | 37,487 shots in `dev` |
| GB D test log loss | `results/metrics_all.csv` | 0.2448 |
| LR D test log loss | `results/metrics_all.csv` | 0.2457 |
| Overlap between train and test | `results/independence_checks.json` | 0 matches, 0 shots |

Tiny differences in the last decimal can come from a different scikit-learn version. Latency numbers will differ, because they depend on your computer (the paper's numbers come from an Apple M4 MacBook Air).

### Step 6: Rebuild the paper tables (optional)
```bash
python make_tables.py
```
This writes every table in the paper to `report/tables/` from the result files.

### Common problems
| Problem | Fix |
|---|---|
| `python` or `pip` not found | use `python3` / `pip3`, or reinstall Python with "Add to PATH" ticked (Windows) |
| error mentioning `pyarrow` or parquet | `pip install pyarrow` |
| download errors | check your internet and run again; it retries automatically |
| "inconsistent numbers of samples" | old files from an earlier run: `rm -rf data/processed/cache models`, then run again |
| laptop gets slow during `train` | normal, it uses all CPU cores |

---

## Data

| Role | Competitions | Matches | Shots |
|---|---|---|---|
| **Training (development)** | Premier League, La Liga, Serie A, Ligue 1, all 2015/16 | **1,517** | **37,487** |
| Main test | World Cup 2022, Euro 2020, Euro 2024, Copa América 2024, AFCON 2023 | 250 | 5,870 |
| Separate test | World Cup 2018 (older data version, whole-number coordinates) | 64 | 1,638 |
| Extra test | Indian Super League 2021/22 | 115 | 3,053 |
| Transfer test | Women's World Cup 2019 and 2023, Women's Euro 2022 and 2025 | 178 | 4,621 |
| **Total** | | **2,124** | **52,669** |

- **Excluded seasons:** every men's season where one team plays every match, such as Barcelona's La Liga seasons, Leverkusen, PSG, Arsenal 2003/04 and Inter Miami. The full list is in `results/single_team_seasons_excluded.csv`.
- **Excluded shots:** 336 penalty shoot-out kicks, 3 shots outside the pitch and 624 penalties. Penalties are evaluated separately.
- **Match lists:** every match in every split is in `splits/` (`dev_matches.csv`, `test_matches.csv`, and so on).
- **The data is not in this repository.** It belongs to StatsBomb, and the code downloads it for you.

## Method in short

- **41 features in 5 groups:**
  - basic shot (13): location, distance, angle, body part, shot type and tags
  - freeze-frame (18): goalkeeper position, defenders near the shooter or in the shooting lane, share of the goal hidden by players
  - passing (5)
  - rebound (2)
  - match context (3)

  How each feature is calculated is in Section 4 of the paper and in `freeze_frame_features()` in `xg_model.py`.
- **No leakage:** possession duration runs from the start of the possession up to the shot only, and a unit test checks this.
- **Training:** 5-fold cross-validation stratified by goal and **grouped by match**, on development data only.
- **Experiments:** cumulative feature sets A to D, leave-one-group-out, two baselines, and comparison with StatsBomb's xG.
- **Calibration:** the model is fitted on 4 development folds, and Platt and isotonic maps are fitted on the 5th, then applied unchanged to the tests.
- **Uncertainty:** paired bootstrap over matches (1,000 resamples) for every comparison.

## Independence of the evaluation

No model or metric is ever scored against reference data derived from its own input data. The code checks this and saves the result to `results/independence_checks.json`:
- No match, shot or competition-season appears in both the training data and any test set. The code stops if one ever does.
- Tuning, feature-set choice and calibration use training matches only. The test sets are scored once.
- The target is always the real outcome (goal or not). StatsBomb's xG is only a competing predictor scored against the same goals, never a target or a feature.

## Latency

No real-time claim is made, but latency is measured and reported as a curve (`results/latency.csv`, `figures/fig_latency.png`).
- **Hardware:** MacBook Air, Apple M4, 16 GB RAM, one CPU thread, no GPU, Python 3.14
- **Budget:** 100 ms per shot, from raw shot event to xG (example for live use)
- **One shot at a time, over 600 test shots:**

| Model | p50 | p95 | p99 |
|---|---|---|---|
| LR D | 4.5 ms | 4.6 ms | 4.6 ms |
| GB D | 6.3 ms | 6.5 ms | 6.8 ms |

- **In batches:** about 0.05 ms per shot.
- **Quality against latency:** gradient boosting with 25 to 600 trees goes from log loss 0.275 to 0.245. Logistic regression reaches 0.246 at the lowest cost.
- **On a 2.3 GHz cloud CPU:** the same steps were about 5x slower (p99 about 44 ms), still well inside the budget.

<p align="center"><img src="figures/fig_latency.png" width="85%"></p>

Run `python xg_model.py --stage latency` to measure it on your own computer.

## Repository layout

```
xg_model.py          the whole pipeline (download, features, models, calibration, evaluation, latency, figures)
make_tables.py       builds the paper's LaTeX tables from results/
test_xg_model.py     17 unit tests (geometry, leakage, calibration, bootstrap)
requirements.txt     Python libraries
splits/              list of matches in each split
results/             every number in the paper (CSV / JSON)
models/              fitted models (.joblib)
figures/             all figures in the paper
report/              paper source (final_report.tex), tables/, refs.bib, final_report.pdf
```

Key result files:

| File | Contents |
|---|---|
| `results/metrics_all.csv` | every model on every evaluation set |
| `results/bootstrap_intervals.csv` | 95% intervals |
| `results/bootstrap_differences.csv` | paired differences between models |
| `results/reliability_bins.csv` | calibration bins with shot and goal counts |
| `results/rounding_check.csv` | the World Cup 2018 coordinate-precision test |
| `results/latency.csv` | timing and the quality-vs-latency curve |
| `results/tuning_results.csv` | every hyper-parameter setting tried |

## Limitations

- **Time and competition are mixed up:** all training data is from 2015/16 and the tests are from 2021–24, so this design can't separate the two.
- **Small samples:** 533 test goals. Single-tournament results have wide intervals.
- **StatsBomb's xG is a closed model** and may have been trained on the test tournaments.
- **Freeze-frames only show players visible on the broadcast.**

## Data attribution

This project uses **StatsBomb Open Data** (https://github.com/hudl/open-data). The data belong to StatsBomb (Hudl) and are used for **non-commercial research** under their licence and attribution terms. They are not included in this repository.
