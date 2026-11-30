# New England electricity: data sources and models, one dashboard

Forecasting **Connecticut's hourly electricity load** (ISO New England, zone 4004) for the next 24 hours. This repo
brings together two course projects built on the same data:

- **OPIM 5512, Applied Data Science**: scikit-learn models ([`energy-forecasting`](https://github.com/ShrutiPatel0311/energy-forecasting))
- **OPIM 5509, Introduction to Deep Learning**: Keras models ([`energy-forecasting-dl`](https://github.com/ShrutiPatel0311/energy-forecasting-dl))

It asks two questions, each with its own part of the dashboard:

1. **Does more data help?** Both projects use one weather station (Bradley Airport) and a federal-holiday flag. Here we
   add nearby airports, wind, the festive season and solar, and measure what each one is worth (EV charging ports are
   shown as context).
2. **Does a more advanced model help?** Twelve models, from "same hour yesterday" to a Transformer, all trained by the
   same rules and scored on the **same 2026 forecasts**.

## How it fits together

```
notebooks/  01_build_dataset ─┐
            02_data_sources  ─┤─► data/processed/, data/external/
            03_ml_models     ─┤
            04_dl_models     ─┤─► results/metrics/*.json, results/predictions/*.csv.gz
            05_ablation      ─┘─► results/ablation.json
src/energy_common.py              shared by every notebook: data, HRRR rule, features, ONE scoring function
dashboard/app.py                  Streamlit app; reads only data/ and results/
```

| Notebook | What it does | Where to run | Time |
|---|---|---|---|
| `01_build_dataset` | the data, a first look, the 2026 test set, the yardstick | Colab or local | 1 min |
| `02_data_sources` | downloads airports (Iowa State Mesonet) and EV ports (NREL); wind, festive and solar evidence | **Colab** (needs the internet) | 3 min |
| `03_ml_models` | baselines → Ridge → random forest → gradient boosting → quantile forest → The Outlier → XGBoost | Colab or local | 2 min |
| `04_dl_models` | MLP → LSTM (FP1) → Conv1D + GRU ensemble (FP2) → Transformer | **Colab T4 GPU** | ~20 min |
| `05_ablation` | the same model with one data source added at a time | Colab or local | 3 min |

## The rules every model follows

- **Train** 2023-2024 · **validate** 2025 (settings, early stopping, range width) · **test** 2026 (Jan to mid-October), once.
- A forecast is issued at hour T for T+1 … T+24, knowing the load up to T-1.
- **Test weather is the HRRR forecast that was really available** (newest run ready 3 hours before T), never the weather
  that happened. That's why scores here are higher than the courses' perfect-weather tests.
- **Score:** CRPS from an 80% range (low / expected / high), in MW, lower is better. For a model without a range it
  equals the MAE. **Skill** = 1 − CRPS ÷ (same hour yesterday's error), per lead block, averaged (the 5509 leaderboard).
- The ablation (notebook 05) is the exception: there is no forecast archive for the extra airports, so it uses the
  weather that happened and holds out each year in turn.

## Running the notebooks in Colab

1. **Once:** create a [fine-grained GitHub token](https://github.com/settings/personal-access-tokens/new) for this repo
   with **Contents: Read and write**. In Colab, click the 🔑 **Secrets** icon, add `GITHUB_TOKEN`, and turn on
   **Notebook access**.
2. Open a notebook from GitHub (**File → Open notebook → GitHub**, tick "Include private repos"), run all.
3. The first cell clones this repo into `/content`, installs `requirements-colab.txt` and loads `src/energy_common.py`.
   The last cell commits the notebook's results and **pushes them to GitHub**, so the dashboard picks them up.

Run them in order the first time (01 → 02 → 03 → 04 → 05). After that, rerun any one on its own.

## Running the dashboard

Locally:
```bash
pip install -r dashboard/requirements.txt
```
```bash
streamlit run dashboard/app.py
```

To share it: [Streamlit Community Cloud](https://share.streamlit.io) → **Create app** → this repo, main file
`dashboard/app.py`. It works with a private repo (you sign in with GitHub) and redeploys when results are pushed.

## Data credits

Load: ISO New England (ISO Express). Weather: Iowa State Mesonet (ASOS stations), the National Weather Service and
NOAA's HRRR. EV charging stations: NREL Alternative Fuels Data Center. Course data, recipes and the leaderboard scoring:
Dr. Dave Wanik, UConn (OPIM 5512 and OPIM 5509).
