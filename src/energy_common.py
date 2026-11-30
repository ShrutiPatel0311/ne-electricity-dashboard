"""Shared tools for every notebook and the dashboard.

One place for: the data, the HRRR forecast a model would really have had, the features, the ONE scoring function and
the results files. Every model in this project is trained and scored with these, so the leaderboard is fair.

The rules, the same for every model:
    train      2023-2024 (Connecticut time)
    validation 2025        (pick settings, early stopping, range width)
    test       2026 to mid-October, scored ONCE, fed the HRRR forecast that was really available (never perfect weather)
A forecast is issued at hour T (the hour that just started) for T+1 ... T+24. The load is known up to T-1.
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

LOCAL = "America/New_York"
DATA_URL = "https://raw.githubusercontent.com/drdave-teaching/OPIM5512-notebooks/main/Module4/data/"
LOAD_FILE = "bdl_ct_load_hourly_2023_2026.csv"
HRRR_FILE = "bdl_hrrr_asissued_2023_2026.csv.gz"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
EXTERNAL_DIR = os.path.join(ROOT, "data", "external")
RESULTS_DIR = os.path.join(ROOT, "results")

WEATHER = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct"]   # Bradley, both courses
HRRR_VARS = WEATHER + ["solar_wm2"]                                                          # the HRRR archive adds sunlight
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
CLASS_FEATURES = CALENDAR + WEATHER + ["load_yesterday_mw"]                                  # the 11 inputs of OPIM 5512

TRAIN_YEARS = (2023, 2024)
VALID_YEAR = 2025
TEST_YEAR = 2026
LOOKBACK = 168            # the past week
HORIZON = 24              # the next day
HRRR_READY_HOURS = 3      # an HRRR run can be used about 3 hours after it starts (OPIM 5509 rule)
QUANTILES = (0.1, 0.5, 0.9)
SEED = 42

_HOLIDAYS = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
_HOUR = pd.Timedelta(hours=1)


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
def _cached(name):
    """Read a class data file, downloading it once into data/raw/."""
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, name)
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(DATA_URL + name, path)
    return path


def load_hourly():
    """Bradley weather (what really happened) + Connecticut load, one row per UTC hour, every hour present."""
    df = pd.read_csv(_cached(LOAD_FILE), index_col="hour_utc", parse_dates=["hour_utc"]).sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", name="hour_utc"))
    return df


def load_hrrr_archive():
    """Every HRRR forecast for Bradley as it was issued: init_utc = when the run started, hour_utc = the hour forecast."""
    return pd.read_csv(_cached(HRRR_FILE), parse_dates=["init_utc", "hour_utc"])


def local_year(index):
    return pd.DatetimeIndex(index).tz_convert(LOCAL).year


def period_of(index):
    """'train', 'valid' or 'test' for each hour, by its Connecticut year."""
    year = local_year(index)
    return np.select([np.isin(year, TRAIN_YEARS), year == VALID_YEAR, year == TEST_YEAR], ["train", "valid", "test"], "other")


# ---------------------------------------------------------------------------------------------------------------------
# The HRRR forecast you would really have had
# ---------------------------------------------------------------------------------------------------------------------
class HRRR:
    """The as-issued HRRR archive as a cube [run, lead 0-48, variable] (unscaled), plus the rule for which run a
    forecast issued at hour T gets: the newest run that started at least HRRR_READY_HOURS before T and still reaches
    T+24 (the same rule as forecast-24h-dl and FP2)."""

    def __init__(self, archive=None):
        archive = load_hrrr_archive() if archive is None else archive
        self.inits = pd.DatetimeIndex(sorted(archive["init_utc"].unique()))
        self._init_ns = self.inits.as_unit("ns").asi8
        self.cube = np.full((len(self.inits), 49, len(HRRR_VARS)), np.nan, dtype="float32")
        run = self.inits.get_indexer(archive["init_utc"])
        lead = ((archive["hour_utc"] - archive["init_utc"]) / _HOUR).round().astype(int).values
        ok = (lead >= 0) & (lead <= 48)
        for j, column in enumerate(HRRR_VARS):
            self.cube[run[ok], lead[ok], j] = archive[column].values[ok]

    def run_for(self, issue_hours, rank=0):
        """Position of the rank-th newest usable run for each issue hour (-1 = none), and the lead of hour T+1."""
        issue_ns = pd.DatetimeIndex(issue_hours).as_unit("ns").asi8
        ready_ns = issue_ns - HRRR_READY_HOURS * 3600 * 10**9
        position = np.searchsorted(self._init_ns, ready_ns, side="right") - 1 - rank
        first_lead = np.where(position >= 0, (issue_ns - self._init_ns[np.maximum(position, 0)]) // (3600 * 10**9) + 1, 99)
        position = np.where(first_lead + HORIZON - 1 > 48, -1, position)
        return position, first_lead

    def next_day(self, issue_hours, rank=0):
        """Weather for T+1 ... T+24 from that run: array (issues, 24, len(HRRR_VARS)), and a mask of complete ones."""
        position, first_lead = self.run_for(issue_hours, rank)
        leads = np.clip(first_lead[:, None] + np.arange(HORIZON)[None, :], 0, 48)
        weather = self.cube[np.maximum(position, 0)[:, None], leads]
        ok = (position >= 0) & ~np.isnan(weather).any(axis=(1, 2))
        weather[~ok] = np.nan
        return weather, ok

    def at_lead(self, target_hours, hours_ahead):
        """For each target hour: the weather from the forecast issued hours_ahead hours earlier (one lead per hour)."""
        target_hours = pd.DatetimeIndex(target_hours)
        hours_ahead = np.broadcast_to(np.asarray(hours_ahead), (len(target_hours),))
        issue = target_hours - pd.to_timedelta(hours_ahead, unit="h")
        weather, ok = self.next_day(issue)
        values = weather[np.arange(len(target_hours)), hours_ahead - 1]
        return pd.DataFrame(values, index=target_hours, columns=HRRR_VARS)


# ---------------------------------------------------------------------------------------------------------------------
# Calendar: the class flags + the festive season
# ---------------------------------------------------------------------------------------------------------------------
def calendar_features(hours_utc):
    """The class calendar (Connecticut time): hour, day of week, month, weekend, federal holiday."""
    hours_utc = pd.DatetimeIndex(hours_utc)
    local = hours_utc.tz_convert(LOCAL)
    out = pd.DataFrame(index=hours_utc)
    out["hour"] = local.hour
    out["day_of_week"] = local.dayofweek
    out["month"] = local.month
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    out["is_holiday"] = local.tz_localize(None).normalize().isin(_HOLIDAYS).astype(int)
    return out


SEASON_FEATURES = ["in_holiday_season", "days_to_christmas", "is_holiday_eve", "is_bridge_day", "is_school_break"]


def season_features(hours_utc):
    """The festive season, beyond the federal holiday flag:
    in_holiday_season  Thanksgiving to New Year's Day (lights on, offices half empty, shops busy)
    days_to_christmas  0-40 counting down to Dec 25 (40 = further away)
    is_holiday_eve     Christmas Eve, New Year's Eve, the day before Thanksgiving
    is_bridge_day      a workday squeezed between a holiday and a weekend (Black Friday, a Monday before a Tuesday holiday...)
    is_school_break    Connecticut's usual breaks: Dec 24 - Jan 1, the February and April vacation weeks, summer"""
    local = pd.DatetimeIndex(hours_utc).tz_convert(LOCAL).tz_localize(None)
    day = local.normalize()
    out = pd.DataFrame(index=pd.DatetimeIndex(hours_utc))
    thanksgiving = {d.year: d for d in _HOLIDAYS if d.month == 11 and d.day >= 22}
    tg = pd.DatetimeIndex([thanksgiving.get(y, pd.Timestamp(y, 11, 25)) for y in day.year])
    after_tg = day >= tg
    new_year = (day.month == 1) & (day.day == 1)
    out["in_holiday_season"] = (after_tg | new_year).astype(int)
    christmas = pd.DatetimeIndex([pd.Timestamp(y, 12, 25) for y in day.year])
    out["days_to_christmas"] = np.clip((christmas - day).days, 0, 40)
    out.loc[day > christmas, "days_to_christmas"] = 40
    eve = ((day.month == 12) & np.isin(day.day, [24, 31])) | (day == tg - pd.Timedelta(days=1))
    out["is_holiday_eve"] = eve.astype(int)
    workday = day.dayofweek < 5
    holiday = day.isin(_HOLIDAYS)
    prev_off = (day - pd.Timedelta(days=1)).isin(_HOLIDAYS) | ((day - pd.Timedelta(days=1)).dayofweek >= 5)
    next_off = (day + pd.Timedelta(days=1)).isin(_HOLIDAYS) | ((day + pd.Timedelta(days=1)).dayofweek >= 5)
    near_holiday = (day - pd.Timedelta(days=1)).isin(_HOLIDAYS) | (day + pd.Timedelta(days=1)).isin(_HOLIDAYS)
    out["is_bridge_day"] = (workday & ~holiday & prev_off & next_off & near_holiday).astype(int)
    winter = ((day.month == 12) & (day.day >= 24)) | new_year
    february = (day.month == 2) & (day.day >= 16) & (day.day <= 20)
    april = (day.month == 4) & (day.day >= 13) & (day.day <= 17)
    summer = ((day.month == 6) & (day.day >= 20)) | (day.month == 7) | ((day.month == 8) & (day.day <= 26))
    out["is_school_break"] = (winter | february | april | summer).astype(int)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The extra data sources (notebook 02 collects them, notebook 05 measures what each one is worth)
# ---------------------------------------------------------------------------------------------------------------------
AIRPORTS = {   # ASOS stations around Connecticut's load (Bradley, BDL, is already in the class data)
    "HFD": "Hartford-Brainard, CT", "BDR": "Bridgeport, CT", "HVN": "New Haven, CT", "GON": "Groton-New London, CT",
    "ORH": "Worcester, MA", "PVD": "Providence, RI", "HPN": "White Plains, NY"}
AIRPORT_VARS = ["temp_f", "dewpoint_f"]
WIND_FEATURES = ["wind_gust_mph", "wind_dir_sin", "wind_dir_cos", "feels_like_f"]
SOLAR_FEATURES = ["solar_wm2"]


def airports_path():
    return os.path.join(EXTERNAL_DIR, "airports_hourly.csv.gz")


def load_airports():
    """The airport weather notebook 02 saved (one column per station and variable, e.g. temp_f_HFD), or None."""
    path = airports_path()
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, index_col="hour_utc", parse_dates=["hour_utc"])


def airport_features(airports):
    """Each airport's temperature and dewpoint, plus the average temperature over all of them (a regional reading)."""
    if airports is None:
        return None
    out = airports.copy()
    temps = [c for c in out.columns if c.startswith("temp_f_")]
    out["temp_f_region_mean"] = out[temps].mean(axis=1)
    out["temp_f_region_spread"] = out[temps].max(axis=1) - out[temps].min(axis=1)
    return out


def wind_features(df):
    """Wind beyond the class's wind speed, from the class file: gusts, direction (as sine/cosine, so 359° is next to
    1°) and the 'feels like' temperature (wind chill in winter, heat index in summer)."""
    out = pd.DataFrame(index=df.index)
    out["wind_gust_mph"] = df["wind_gust_mph"].fillna(df["wind_speed_mph"])
    direction = np.deg2rad(df["wind_dir_deg"].fillna(0))
    calm = df["wind_speed_mph"].fillna(0) < 1
    out["wind_dir_sin"] = np.where(calm, 0.0, np.sin(direction))
    out["wind_dir_cos"] = np.where(calm, 0.0, np.cos(direction))
    out["feels_like_f"] = df["feels_like_f"].fillna(df["temp_f"])
    return out


def solar_features(hrrr, hours):
    """Sunlight reaching the ground at Bradley (W/m²). There is no measured sunlight in the class data, so this takes
    the HRRR's shortest-range forecast for each hour (the run ready 1 hour before it), which is very close to what
    happened. Rooftop solar panels are 'behind the meter': when the sun shines they cut the load ISO-NE sees."""
    return hrrr.at_lead(pd.DatetimeIndex(hours), 1)[SOLAR_FEATURES]


def load_ev():
    """EV charging ports by state and month (notebook 02, from NREL's Alternative Fuels Data Center), or None."""
    path = os.path.join(EXTERNAL_DIR, "ev_ports_monthly.csv")
    return pd.read_csv(path, parse_dates=["month"]) if os.path.exists(path) else None


# ---------------------------------------------------------------------------------------------------------------------
# Tabular features (the OPIM 5512 way: one row per target hour)
# ---------------------------------------------------------------------------------------------------------------------
def load_yesterday(target_hours, hours_ahead, load):
    """Same hour yesterday, but only if it was over when the forecast was issued: for 24 hours ahead that hour is the
    issue hour itself, which isn't over yet, so the hour before it is used (the class fallback)."""
    target_hours = pd.DatetimeIndex(target_hours)
    hours_ahead = np.broadcast_to(np.asarray(hours_ahead), (len(target_hours),))
    yesterday = load.reindex(target_hours - pd.Timedelta(hours=24)).values
    before = load.reindex(target_hours - pd.Timedelta(hours=25)).values
    return np.where((hours_ahead >= 24) | np.isnan(yesterday), before, yesterday)


def tabular_features(target_hours, weather, load, hours_ahead=1, extra=None):
    """The 11 class inputs for each target hour. weather: a table indexed by target hour with the WEATHER columns.
    extra: optional table(s) indexed by target hour, joined on (new data sources for the ablation)."""
    target_hours = pd.DatetimeIndex(target_hours)
    X = calendar_features(target_hours)
    for column in WEATHER:
        X[column] = weather[column].reindex(target_hours).values
    X["load_yesterday_mw"] = load_yesterday(target_hours, hours_ahead, load)
    X = X[CLASS_FEATURES]
    for table in ([] if extra is None else extra if isinstance(extra, list) else [extra]):
        X = X.join(table.reindex(target_hours))
    return X


def forecast_issues(df, hrrr, year, need_week=True):
    """The issue hours of one Connecticut year that every model can forecast: the HRRR run reaches all 24 hours,
    the 24 actual loads exist, and (need_week) the past week of load is complete."""
    load = df["load_mw"]
    hours = df.index[(local_year(df.index) == year)]
    _, ok = hrrr.next_day(hours)
    future = np.stack([load.reindex(hours + h * _HOUR).values for h in range(1, HORIZON + 1)], axis=1)
    ok &= ~np.isnan(future).any(axis=1)
    if need_week:
        past = np.stack([load.reindex(hours - h * _HOUR).values for h in range(1, LOOKBACK + 1)], axis=1)
        ok &= ~np.isnan(past).any(axis=1)
    return hours[ok]


def issue_frame(issue_hours, hrrr, df, rank=0):
    """One row per (issue hour, hours ahead 1-24): the target hour, the HRRR weather for it, the actual load and the
    same-hour-yesterday yardstick. This long table is what every model fills with low / expected / high."""
    issue_hours = pd.DatetimeIndex(issue_hours)
    weather, ok = hrrr.next_day(issue_hours, rank)
    n = len(issue_hours)
    frame = pd.DataFrame({"issue_utc": np.repeat(issue_hours, HORIZON),
                          "hours_ahead": np.tile(np.arange(1, HORIZON + 1), n)})
    frame["target_utc"] = frame["issue_utc"] + pd.to_timedelta(frame["hours_ahead"], unit="h")
    for j, column in enumerate(HRRR_VARS):
        frame[column] = weather[:, :, j].ravel()
    load = df["load_mw"]
    frame["actual_mw"] = load.reindex(frame["target_utc"]).values
    frame["yesterday_mw"] = load.reindex(frame["target_utc"] - pd.Timedelta(hours=24)).values
    return frame


def frame_features(frame, df, extra=None):
    """tabular_features for every row of an issue_frame (weather = that row's HRRR forecast)."""
    weather = frame[WEATHER].set_index(pd.DatetimeIndex(frame["target_utc"]))
    target = pd.DatetimeIndex(frame["target_utc"])
    X = calendar_features(target)
    for column in WEATHER:
        X[column] = weather[column].values
    X["load_yesterday_mw"] = load_yesterday(target, frame["hours_ahead"].values, df["load_mw"])
    X = X[CLASS_FEATURES].reset_index(drop=True)
    for table in ([] if extra is None else extra if isinstance(extra, list) else [extra]):
        X = X.join(table.reindex(target).reset_index(drop=True))
    return X


def training_rows(df, hrrr, years, forecast_weather=True, seed=SEED, extra=None):
    """Training table for a tabular model: every hour of `years` with the weather that happened, plus (forecast_weather)
    the same hours with the HRRR forecast from 1-24 hours earlier, a random lead per hour (The Outlier's recipe)."""
    load = df["load_mw"]
    hours = df.index[np.isin(local_year(df.index), years)]
    parts = [tabular_features(hours, df, load, 1, extra)]
    if forecast_weather:
        lead = np.random.default_rng(seed).integers(1, HORIZON + 1, len(hours))
        parts.append(tabular_features(hours, hrrr.at_lead(hours, lead), load, lead, extra))
    X = pd.concat(parts)
    y = load.reindex(X.index)
    keep = X.notna().all(axis=1).values & y.notna().values
    return X[keep], y[keep]


# ---------------------------------------------------------------------------------------------------------------------
# The ONE scoring function
# ---------------------------------------------------------------------------------------------------------------------
def crps(actual, low, expected, high):
    """The leaderboards' CRPS per hour (MW, lower is better), from an 80% range. With no range it equals |miss|."""
    actual = np.asarray(actual, dtype=float)
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    outside = np.clip(low - actual, 0, None) + np.clip(actual - high, 0, None)
    return (0.5 * np.abs(actual - np.asarray(expected, dtype=float)) + 0.1 * (high - low) + outside) / 1.5


LEAD_BLOCKS = [(1, 6), (7, 12), (13, 18), (19, 24)]


def score(pred):
    """Score a filled issue_frame (columns actual_mw, low_mw, expected_mw, high_mw, yesterday_mw, hours_ahead).
    CRPS skill = 1 - CRPS / same-hour-yesterday error, worked out per lead block and averaged (the 5509 leaderboard)."""
    a = pred["actual_mw"].values
    lo, mid, hi = pred["low_mw"].values, pred["expected_mw"].values, pred["high_mw"].values
    c = crps(a, lo, mid, hi)
    base = np.abs(a - pred["yesterday_mw"].values)
    lead = pred["hours_ahead"].values
    skills = []
    for first, last in LEAD_BLOCKS:
        block = (lead >= first) & (lead <= last)
        skills.append(1 - np.nanmean(c[block]) / np.nanmean(base[block]))
    has_range = bool(np.nanmax(hi - lo) > 0)
    return {"mae_mw": round(float(np.nanmean(np.abs(a - mid))), 1),
            "crps_mw": round(float(np.nanmean(c)), 1),
            "crps_skill": round(float(np.mean(skills)), 3),
            "inside_pct": round(100 * float(np.nanmean((a >= lo) & (a <= hi))), 1) if has_range else None,
            "width_mw": round(float(np.nanmean(hi - lo))) if has_range else None,
            "peak_mae_mw": round(float(np.nanmean(np.abs(a - mid)[a >= np.nanquantile(a, 0.95)])), 1),
            "n_forecasts": int(pred["issue_utc"].nunique()),
            "n_hours": int(len(pred))}


def widen(pred, factor):
    """Stretch low and high around the expected value (range_widen in both courses' model cards)."""
    out = pred.copy()
    out["low_mw"] = pred["expected_mw"] - factor * (pred["expected_mw"] - pred["low_mw"])
    out["high_mw"] = pred["expected_mw"] + factor * (pred["high_mw"] - pred["expected_mw"])
    return out


def pick_widen(pred_valid, factors=np.round(np.arange(0.8, 2.51, 0.05), 2)):
    """The range_widen with the lowest CRPS on the validation year (CRPS is proper: its best width is the honest one)."""
    scores = [float(np.nanmean(crps(p["actual_mw"], p["low_mw"], p["expected_mw"], p["high_mw"])))
              for p in (widen(pred_valid, f) for f in factors)]
    return float(factors[int(np.argmin(scores))])


def fill(frame, low, expected, high=None):
    """Copy of an issue_frame with the model's numbers in it (point model: give expected only), sorted low<=mid<=high."""
    out = frame.copy()
    expected = np.asarray(expected, dtype=float)
    low = expected if low is None else np.asarray(low, dtype=float)
    high = expected if high is None else np.asarray(high, dtype=float)
    three = np.sort(np.column_stack([low, expected, high]), axis=1)
    out["low_mw"], out["expected_mw"], out["high_mw"] = three[:, 0], three[:, 1], three[:, 2]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Results files: what the dashboard reads
# ---------------------------------------------------------------------------------------------------------------------
def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def breakdown(pred):
    """Average miss by hours ahead, Connecticut hour of day and month: for the dashboard's 'where does it miss' views."""
    target_local = pd.DatetimeIndex(pred["target_utc"]).tz_convert(LOCAL)
    miss = np.abs(pred["actual_mw"].values - pred["expected_mw"].values)
    c = crps(pred["actual_mw"], pred["low_mw"], pred["expected_mw"], pred["high_mw"])
    out = {}
    for key, groups in [("by_hours_ahead", pred["hours_ahead"].values), ("by_hour_of_day", target_local.hour),
                        ("by_month", target_local.month)]:
        table = pd.DataFrame({"g": groups, "mae": miss, "crps": c}).groupby("g").mean().round(1)
        out[key] = {"key": [int(k) for k in table.index], "mae_mw": table["mae"].tolist(), "crps_mw": table["crps"].tolist()}
    return out


def save_result(name, family, pred, course="", description="", details=None, keep_issue_hour_local=0):
    """Write results/metrics/<slug>.json (scores, breakdowns, details) and results/predictions/<slug>.csv.gz (the
    forecasts issued at one Connecticut hour each day, default midnight: they tile into a continuous line to plot)."""
    os.makedirs(os.path.join(RESULTS_DIR, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "predictions"), exist_ok=True)
    key = slug(name)
    metrics = {"name": name, "slug": key, "family": family, "course": course, "description": description,
               "scored_on": f"{TEST_YEAR}, HRRR forecast weather as issued, 24 h ahead from every issue hour",
               "scores": score(pred), "breakdown": breakdown(pred), "details": details or {},
               "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(RESULTS_DIR, "metrics", key + ".json"), "w") as f:
        json.dump(metrics, f, indent=1)
    issue_local = pd.DatetimeIndex(pred["issue_utc"]).tz_convert(LOCAL)
    keep = pred[issue_local.hour == keep_issue_hour_local]
    cols = ["issue_utc", "hours_ahead", "target_utc", "actual_mw", "low_mw", "expected_mw", "high_mw"]
    keep[cols].round(1).to_csv(os.path.join(RESULTS_DIR, "predictions", key + ".csv.gz"), index=False)
    return metrics


def leaderboard():
    """Every saved model's scores in one table, best CRPS first."""
    rows = []
    folder = os.path.join(RESULTS_DIR, "metrics")
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith(".json"):
            m = json.load(open(os.path.join(folder, name)))
            rows.append({"model": m["name"], "family": m["family"], **m["scores"]})
    return pd.DataFrame(rows).sort_values("crps_mw").reset_index(drop=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------------------------------------------------
# Colab: send results back to GitHub
# ---------------------------------------------------------------------------------------------------------------------
def push_to_github(paths, message):
    """In Colab: commit `paths` (files or folders, relative to the repo) and push them, so the dashboard sees them.
    Locally it does nothing: commit with git yourself."""
    import subprocess
    import sys
    if "google.colab" not in sys.modules:
        print("Not in Colab: nothing pushed. Commit", paths, "with git.")
        return
    run = lambda *args: subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)
    run("config", "user.email", "colab@users.noreply.github.com")
    run("config", "user.name", "Colab notebook")
    run("add", *paths)
    commit = run("commit", "-m", message)
    if "nothing to commit" in commit.stdout:
        print("Nothing new to push.")
        return
    run("pull", "--rebase", "--autostash")
    push = run("push")
    print("Pushed to GitHub." if push.returncode == 0 else "Push failed: " + push.stderr[-400:])
