"""New England electricity: one dashboard for the data sources and the models (OPIM 5512 + OPIM 5509).

Reads only files the notebooks write: results/metrics/*.json, results/predictions/*.csv.gz, results/ablation.json,
data/processed/*, data/external/*. Run:  streamlit run dashboard/app.py
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCAL = "America/New_York"
st.set_page_config(page_title="New England Load Forecasting", page_icon="⚡", layout="wide")

# ---------------------------------------------------------------------------------------------------------------------
# Colors (validated reference palette; dark mode uses its own steps)
# ---------------------------------------------------------------------------------------------------------------------
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
SERIES = (["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"] if DARK else
          ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"])
INK = "#efefef" if DARK else "#191919"
MUTED = "#9c9c9c" if DARK else "#666666"
GRID = "#2e2e2e" if DARK else "#ececec"
FAMILY = {"Baseline": "#8c8c8c", "Machine learning": SERIES[0], "Deep learning": SERIES[1]}


def style(fig, height=380, y_title=None, x_title=None, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13),
                      showlegend=legend, legend=dict(orientation="h", y=1.08, x=0, font=dict(size=12)))
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED), automargin=True,
                     title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED), automargin=True,
                     title_font=dict(color=MUTED, size=12))
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------
@st.cache_data
def load_metrics():
    folder = os.path.join(ROOT, "results", "metrics")
    items = [json.load(open(os.path.join(folder, f))) for f in sorted(os.listdir(folder)) if f.endswith(".json")]
    return {m["name"]: m for m in items}


@st.cache_data
def load_predictions(slug):
    path = os.path.join(ROOT, "results", "predictions", slug + ".csv.gz")
    p = pd.read_csv(path, parse_dates=["issue_utc", "target_utc"])
    p["target_local"] = p["target_utc"].dt.tz_convert(LOCAL).dt.tz_localize(None)
    return p


@st.cache_data
def load_hourly():
    h = pd.read_csv(os.path.join(ROOT, "data", "processed", "hourly.csv.gz"), parse_dates=["hour_utc"])
    h["local"] = h["hour_utc"].dt.tz_convert(LOCAL).dt.tz_localize(None)
    return h


@st.cache_data
def load_optional(*parts, **kwargs):
    path = os.path.join(ROOT, *parts)
    if not os.path.exists(path):
        return None
    return json.load(open(path)) if path.endswith(".json") else pd.read_csv(path, **kwargs)


metrics = load_metrics()
hourly = load_hourly()
ablation = load_optional("results", "ablation.json")
ev = load_optional("data", "external", "ev_ports_monthly.csv", parse_dates=["month"])
airports = load_optional("data", "external", "airports_hourly.csv.gz", parse_dates=["hour_utc"])

board = pd.DataFrame([{"Model": m["name"], "Family": m["family"], "Course": m["course"], **m["scores"],
                       "Trained on": m["details"].get("trained_on", "—")} for m in metrics.values()])
board = board.sort_values("crps_mw").reset_index(drop=True)
yardstick = metrics.get("Same hour yesterday", {}).get("scores", {}).get("mae_mw", np.nan)
best = board.iloc[0]

# ---------------------------------------------------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------------------------------------------------
st.title("Forecasting Connecticut's electricity load, 24 hours ahead")
st.caption("Two courses, one dataset: OPIM 5512 (machine learning) and OPIM 5509 (deep learning). ISO New England load "
           "(Connecticut zone) · Bradley Airport weather · NOAA HRRR forecasts · Jan 2023 – Oct 2026.")

tab_overview, tab_data, tab_sources, tab_models, tab_explorer = st.tabs(
    ["Overview", "The data", "Data sources", "Models", "Forecast explorer"])

# ---------------------------------------------------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------------------------------------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    head, _, tail = best["Model"].partition(": ")
    c1.metric("Best model", head, tail or best["Course"], delta_color="off")
    c2.metric("Its score (CRPS)", f"{best['crps_mw']:.0f} MW",
              f"{100 * (1 - best['crps_mw'] / yardstick):.0f}% better than same hour yesterday", delta_color="off")
    c3.metric("Models compared", f"{len(board)}",
              f"{(board['Family'] == 'Machine learning').sum()} ML · {(board['Family'] == 'Deep learning').sum()} DL · "
              f"{(board['Family'] == 'Baseline').sum()} baselines", delta_color="off")
    c4.metric("Test forecasts (2026)", f"{int(best['n_forecasts']):,}", f"{int(best['n_hours']):,} hours scored",
              delta_color="off")

    st.markdown("#### The project in two questions")
    left, right = st.columns(2)
    with left:
        st.markdown("**1 · Does more data help?** Both courses used one weather station and a holiday flag. We added "
                    "nearby airports, wind, the festive season and solar, and measured what each is worth "
                    "(→ *Data sources*).")
    with right:
        st.markdown("**2 · Does a more advanced model help?** From \"same hour yesterday\" to linear, forests, boosting, "
                    "XGBoost, then MLP, LSTM, Conv+GRU and a Transformer, all scored on the same 2026 forecasts "
                    "(→ *Models*).")

    fig = go.Figure(go.Bar(x=board["crps_mw"], y=board["Model"], orientation="h",
                           marker=dict(color=[FAMILY.get(f, MUTED) for f in board["Family"]], cornerradius=4),
                           text=[f"{v:.0f}" for v in board["crps_mw"]], textposition="outside",
                           textfont=dict(color=INK), customdata=board[["Family", "mae_mw", "crps_skill"]], showlegend=False,
                           hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>CRPS %{x:.1f} MW<br>MAE %{customdata[1]:.1f} MW"
                                         "<br>skill %{customdata[2]:.3f}<extra></extra>"))
    for family, color in FAMILY.items():
        fig.add_trace(go.Bar(x=[None], y=[None], marker_color=color, name=family, orientation="h"))
    fig.update_yaxes(autorange="reversed")
    st.markdown("#### Every model on one test (lower is better)")
    show(style(fig, height=60 + 34 * len(board), x_title="CRPS on 2026, HRRR forecast weather (MW)").update_layout(hovermode="closest", bargap=0.25))
    st.caption("CRPS rewards an honest 80% range; for a model with no range it equals the average miss (MAE). Every "
               "forecast is made at hour T for T+1…T+24 with the HRRR weather forecast that was really available then.")

# ---------------------------------------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------------------------------------
with tab_data:
    daily = hourly.set_index("local")["load_mw"].resample("D").agg(["mean", "max"]).dropna()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily["max"], name="daily peak", line=dict(color=SERIES[7], width=1.2)))
    fig.add_trace(go.Scatter(x=daily.index, y=daily["mean"], name="daily average", line=dict(color=SERIES[0], width=2)))
    st.markdown("#### Connecticut's load: a summer peak (air conditioning) and a smaller winter one")
    show(style(fig, y_title="MW"))

    left, right = st.columns(2)
    with left:
        bins = pd.cut(hourly["temp_f"], np.arange(-10, 106, 5))
        u = hourly.groupby(bins, observed=True)["load_mw"].agg(["mean", "count"])
        u = u[u["count"] >= 20]
        fig = go.Figure(go.Scatter(x=[b.mid for b in u.index], y=u["mean"], mode="lines+markers",
                                   line=dict(color=SERIES[0], width=2), marker=dict(size=8),
                                   hovertemplate="%{x}°F: %{y:.0f} MW<extra></extra>"))
        st.markdown("##### The U: load rises on cold *and* hot days")
        show(style(fig, height=330, y_title="average load (MW)", x_title="temperature at Bradley (°F)", legend=False))
    with right:
        season = np.select([hourly["month"].isin([6, 7, 8]), hourly["month"].isin([12, 1, 2])], ["Summer", "Winter"],
                           "Spring / fall")
        fig = go.Figure()
        for i, name in enumerate(["Summer", "Winter", "Spring / fall"]):
            profile = hourly[(season == name) & (hourly["is_weekend"] == 0)].groupby("hour")["load_mw"].mean()
            fig.add_trace(go.Scatter(x=profile.index, y=profile.values, name=name, line=dict(color=SERIES[[1, 0, 2][i]], width=2)))
        st.markdown("##### The daily shape changes with the season (weekdays)")
        show(style(fig, height=330, y_title="average load (MW)", x_title="hour of the day (Connecticut time)"))

    st.markdown("##### The weather a model really gets")
    st.markdown("Tomorrow hasn't happened yet, so live a model is fed a **forecast**. Every model here is trained and "
                "scored the honest way: with NOAA's HRRR forecast as it was issued, the newest run ready 3 hours "
                "before the forecast is made. HRRR misses the temperature by about **2.2 °F one hour ahead and 2.9 °F "
                "a day ahead**, which is why every model scores worse here than on perfect weather.")

# ---------------------------------------------------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------------------------------------------------
with tab_sources:
    st.markdown("#### What extra data does, and what it's worth")
    st.markdown("Both courses forecast from **one weather station** (Bradley) and a federal-holiday flag. We collected "
                "five more kinds of data. First the evidence that each one moves the load, then the ablation: the "
                "same model with one source added at a time.")

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("##### 🌬️ Wind: cold wind pulls heat out of buildings")
        cold = hourly[(hourly["temp_f"] < 40) & hourly["month"].isin([12, 1, 2])].copy()
        cold["band"] = pd.cut(cold["temp_f"], [-10, 10, 20, 25, 30, 35, 40])
        cold["wind"] = np.where(cold["wind_gust_mph"] >= 15, "Windy (gusts ≥ 15 mph)", "Calm (gusts < 15 mph)")
        t = cold.groupby(["band", "wind"], observed=True)["load_mw"].mean().unstack()
        t.index = [f"{int(b.left)} to {int(b.right)}" for b in t.index]
        fig = go.Figure()
        for i, col in enumerate(["Calm (gusts < 15 mph)", "Windy (gusts ≥ 15 mph)"]):
            fig.add_trace(go.Bar(x=t.index, y=t[col], name=col, marker=dict(color=SERIES[[0, 1][i]], cornerradius=4)))
        show(style(fig, height=320, y_title="winter load (MW)", x_title="temperature (°F)").update_layout(
            bargap=0.3, bargroupgap=0.08, hovermode="x"))
        gap = (t.iloc[:, 1] - t.iloc[:, 0]).max()
        st.caption(f"Same temperature, windier → up to **{gap:.0f} MW** more load on the coldest days.")
    with s2:
        st.markdown("##### ☀️ Solar: rooftop panels hide load from the grid")
        mid = hourly[hourly["local"].dt.hour.isin([11, 12, 13]) & hourly["month"].isin([4, 5, 6, 9]) &
                     hourly["temp_f"].between(55, 70) & (hourly["day_of_week"] < 5)].copy()
        mid["sun"] = pd.cut(mid["solar_wm2"], [0, 200, 400, 600, 800, 1100]).astype(str)
        t = mid.groupby("sun", sort=False)["load_mw"].mean()
        t = t.reindex(sorted(t.index, key=lambda s: float(s.strip("(]").split(",")[0])))
        fig = go.Figure(go.Bar(x=t.index, y=t.values, marker=dict(color=SERIES[3], cornerradius=4),
                               hovertemplate="%{x} W/m²: %{y:.0f} MW<extra></extra>"))
        show(style(fig, height=320, y_title="weekday midday load (MW)", x_title="sunlight (W/m²)", legend=False))
        st.caption(f"Spring middays at the same 55–70 °F: the sunniest carry **{t.iloc[0] - t.iloc[-1]:.0f} MW** less "
                   "load than the cloudiest.")

    s3, s4 = st.columns(2)
    with s3:
        st.markdown("##### 🎄 The festive season")
        festive = load_optional("data", "processed", "festive_days.csv")
        dec = hourly[(hourly["local"] >= "2025-12-01") & (hourly["local"] < "2026-01-04")]
        d = dec.set_index("local")["load_mw"].resample("D").mean()
        eve = dec.set_index("local")[["is_holiday_eve", "is_holiday"]].resample("D").max().sum(axis=1) > 0
        fig = go.Figure(go.Bar(x=d.index, y=d.values, marker=dict(color=[SERIES[1] if e else SERIES[0] for e in eve],
                                                                    cornerradius=4),
                               hovertemplate="%{x|%a %b %d}: %{y:.0f} MW<extra></extra>"))
        fig.update_yaxes(range=[d.min() * 0.9, d.max() * 1.03])
        show(style(fig, height=320, y_title="daily average load (MW)", legend=False))
        st.caption("December 2025: the load sags into Christmas week (orange = holidays and holiday eves).")
        if festive is not None:
            st.dataframe(festive, hide_index=True, use_container_width=True)
    with s4:
        st.markdown("##### 🚗 EV charging ports (context)")
        if ev is not None:
            fig = go.Figure()
            for i, state in enumerate(["CT", "MA", "RI", "NH", "VT", "ME"]):
                part = ev[ev["state"] == state]
                fig.add_trace(go.Scatter(x=part["month"], y=part["ports"], name=state, line=dict(color=SERIES[i], width=2)))
            show(style(fig, height=320, y_title="public charging ports"))
            st.caption("A growing new load, but only opening dates are public, not usage, so it's context, not a model input.")
        else:
            st.info("Run notebook 02 in Colab to download the EV charging ports (NREL Alternative Fuels Data Center).")

    st.markdown("---")
    st.markdown("#### The ablation: same model, one more source at a time")
    if ablation is None:
        st.info("Run notebook 05 to measure each data source.")
    else:
        cum = pd.DataFrame(ablation["cumulative"])
        single = pd.DataFrame(ablation["single"])
        subsets = ablation["subsets"]
        if ablation.get("missing_sources"):
            st.warning("Not measured yet: " + ", ".join(ablation["missing_sources"]) + " (run notebook 02 in Colab, then 05).")
        a1, a2 = st.columns([1, 1.2])
        with a1:
            fig = go.Figure(go.Bar(x=cum["step"], y=cum["all hours"], marker=dict(color=SERIES[0], cornerradius=4),
                                   text=[f"{v:.1f}" for v in cum["all hours"]], textposition="outside",
                                   textfont=dict(color=INK), hovertemplate="%{x}: %{y:.1f} MW<extra></extra>"))
            fig.update_yaxes(range=[cum["all hours"].min() * 0.9, cum["all hours"].max() * 1.04])
            show(style(fig, height=360, y_title="MAE, all hours (MW)", legend=False))
            st.caption(ablation["model"] + ".")
        with a2:
            base_row = single.iloc[0]
            gains = pd.DataFrame({s: base_row[s] - single[s] for s in subsets}).iloc[1:]
            gains.index = single["source"].iloc[1:].str.replace("Bradley + ", "", regex=False)
            short = [s.split(" (")[0] for s in subsets]
            limit = float(np.abs(gains.values).max()) or 1
            fig = go.Figure(go.Heatmap(z=gains.values, x=short, y=gains.index, zmid=0, zmin=-limit, zmax=limit,
                                       colorscale=[[0, SERIES[7]], [0.5, "#383838" if DARK else "#efefef"], [1, SERIES[0]]],
                                       text=[[f"{v:+.1f}" for v in row] for row in gains.values], texttemplate="%{text}",
                                       textfont=dict(color=INK), xgap=2, ygap=2,
                                       hovertemplate="%{y} on %{x}: %{z:+.1f} MW<extra></extra>",
                                       colorbar=dict(title="MW better", tickfont=dict(color=MUTED))))
            show(style(fig, height=360, legend=False).update_layout(hovermode="closest"))
            st.caption("Each source alone on top of Bradley: MW less error than Bradley only, on the hours it's about "
                       "(blue = helps, red = hurts).")
        if airports is not None:
            st.markdown("##### ✈️ Nearby airports")
            temps = airports.set_index("hour_utc").filter(like="temp_f_")
            corr = temps.join(hourly.set_index("hour_utc")["load_mw"]).corr()["load_mw"].drop("load_mw").sort_values()
            st.bar_chart(corr.rename(lambda c: c.replace("temp_f_", "")), horizontal=True)

# ---------------------------------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------------------------------
with tab_models:
    st.markdown("#### The leaderboard")
    families = st.multiselect("Families", list(FAMILY), default=list(FAMILY))
    view = board[board["Family"].isin(families)]
    st.dataframe(view.rename(columns={"crps_mw": "CRPS (MW)", "mae_mw": "MAE (MW)", "crps_skill": "Skill vs yesterday",
                                      "inside_pct": "Inside 80% range (%)", "width_mw": "Range width (MW)",
                                      "peak_mae_mw": "MAE on peak hours (MW)"})
                 [["Model", "Family", "Course", "CRPS (MW)", "MAE (MW)", "Skill vs yesterday", "Inside 80% range (%)",
                   "Range width (MW)", "MAE on peak hours (MW)", "Trained on"]],
                 hide_index=True, use_container_width=True)

    if "slots" not in st.session_state:
        st.session_state.slots = {}
    default = [m for m in [best["Model"], "XGBoost quantiles", "Conv1D + GRU ensemble", "Transformer", "Same hour yesterday"]
               if m in metrics][:4]
    chosen = st.multiselect("Compare models (up to 6)", list(board["Model"]), default=default, max_selections=6)
    slots = st.session_state.slots
    for m in list(slots):
        if m not in chosen:
            del slots[m]
    for m in chosen:
        if m not in slots:
            slots[m] = min(set(range(6)) - set(slots.values()))
    color = lambda m: SERIES[slots[m]]

    left, right = st.columns(2)
    for col, key, title, x_title in [(left, "by_hours_ahead", "Error grows the further ahead", "hours ahead"),
                                     (right, "by_hour_of_day", "Error by hour of the day", "hour (Connecticut time)")]:
        fig = go.Figure()
        for m in chosen:
            b = metrics[m]["breakdown"][key]
            fig.add_trace(go.Scatter(x=b["key"], y=b["mae_mw"], name=m, line=dict(color=color(m), width=2)))
        with col:
            st.markdown("##### " + title)
            show(style(fig, height=340, y_title="MAE (MW)", x_title=x_title))

    left, right = st.columns(2)
    with left:
        st.markdown("##### Range models: honest and sharp?")
        rng = board[board["inside_pct"].notna()]
        fig = go.Figure()
        fig.add_vline(x=80, line=dict(color=MUTED, dash="dot", width=1))
        for _, r in rng.iterrows():
            fig.add_trace(go.Scatter(x=[r["inside_pct"]], y=[r["width_mw"]], mode="markers+text", name=r["Model"],
                                     text=[r["Model"]], textposition="top center", textfont=dict(color=INK, size=11),
                                     marker=dict(size=12, color=FAMILY.get(r["Family"], MUTED), line=dict(color="white", width=2)),
                                     hovertemplate=f"<b>{r['Model']}</b><br>inside %{{x:.1f}}%<br>width %{{y:.0f}} MW<br>"
                                                   f"CRPS {r['crps_mw']:.1f} MW<extra></extra>"))
        show(style(fig, height=340, y_title="average range width (MW)", x_title="actual load inside the 80% range (%)",
                   legend=False).update_layout(hovermode="closest"))
        st.caption("Aim: about 80% inside (dotted line) with the narrowest range.")
    with right:
        st.markdown("##### Model details")
        pick = st.selectbox("Model", list(board["Model"]), index=0)
        m = metrics[pick]
        st.markdown(f"**{m['name']}** · {m['family']} · {m['course']}")
        st.write(m["description"])
        details = {k: v for k, v in m["details"].items() if k != "importance_mae_mw"}
        st.json(details, expanded=False)
        if "importance_mae_mw" in m["details"]:
            imp = pd.Series(m["details"]["importance_mae_mw"]).sort_values()
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker=dict(color=SERIES[0], cornerradius=4),
                                   hovertemplate="%{y}: +%{x:.1f} MW<extra></extra>"))
            show(style(fig, height=300, x_title="MAE worse when shuffled (MW)", legend=False).update_layout(hovermode="closest"))

# ---------------------------------------------------------------------------------------------------------------------
# Forecast explorer
# ---------------------------------------------------------------------------------------------------------------------
with tab_explorer:
    st.markdown("#### Day-ahead forecasts vs what happened")
    st.caption("Each day's forecast made at midnight for the next 24 hours, with HRRR forecast weather (2026 test year).")
    c1, c2 = st.columns([2, 1])
    with c1:
        models = st.multiselect("Models", list(board["Model"]), default=default[:2], max_selections=3, key="explorer_models")
    sample = load_predictions(metrics[best["Model"]]["slug"])
    days = sorted(sample["target_local"].dt.normalize().unique())
    with c2:
        start = st.select_slider("Week starting", options=days[:-6], value=days[min(len(days) - 7, 190)],
                                 format_func=lambda d: pd.Timestamp(d).strftime("%b %d, %Y"))
    end = pd.Timestamp(start) + pd.Timedelta(days=7)
    fig = go.Figure()
    actual = sample[(sample["target_local"] >= start) & (sample["target_local"] < end)]
    for i, name in enumerate(models):
        p = load_predictions(metrics[name]["slug"])
        p = p[(p["target_local"] >= start) & (p["target_local"] < end)]
        c = SERIES[i]
        if (p["high_mw"] - p["low_mw"]).max() > 0:
            fig.add_trace(go.Scatter(x=p["target_local"], y=p["high_mw"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=p["target_local"], y=p["low_mw"], fill="tonexty", line=dict(width=0),
                                     fillcolor=c + "33", name=name + " 80% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=p["target_local"], y=p["expected_mw"], name=name, line=dict(color=c, width=2),
                                 hovertemplate="%{y:.0f} MW"))
    fig.add_trace(go.Scatter(x=actual["target_local"], y=actual["actual_mw"], name="Actual load",
                             line=dict(color=INK, width=2.5), hovertemplate="%{y:.0f} MW"))
    show(style(fig, height=440, y_title="Connecticut load (MW)"))

    rows = []
    for name in models:
        p = load_predictions(metrics[name]["slug"])
        p = p[(p["target_local"] >= start) & (p["target_local"] < end)]
        rows.append({"Model": name, "MAE this week (MW)": round(float((p["actual_mw"] - p["expected_mw"]).abs().mean()), 1),
                     "Biggest miss (MW)": round(float((p["actual_mw"] - p["expected_mw"]).abs().max()), 0)})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

st.caption("Data: ISO New England (Connecticut load), Iowa State Mesonet and NWS (Bradley weather), NOAA HRRR, NREL AFDC. "
           "Course data and recipes: Dr. Dave Wanik, UConn OPIM 5512 / 5509.")
