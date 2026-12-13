import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Coral Reef Bleaching & Ecosystem Explorer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# DATA CONFIGURATION (EMPIRICAL BCO-DMO + BENCHMARK CLIMATE DATASET)
# ==============================================================================
GLOBAL_DATA_FILES = ["global_bleaching_environmental.csv", "coral.csv"]
CLIMATE_DATA_FILES = ["realistic_ocean_climate_dataset.csv"]

COLUMN_ALIASES = {
    "year": "Date_Year",
    "month": "Date_Month",
    "bleaching": "Percent_Bleaching",
    "bleaching_percent": "Percent_Bleaching",
    "lat": "Latitude_Degrees",
    "lon": "Longitude_Degrees",
    "sst": "SST (°C)",
    "ph": "pH Level",
    "species": "Species Observed",
}

BASE_DIR = Path(__file__).resolve().parent


def find_file(filename: str) -> Path | None:
    search_dirs = [
        BASE_DIR,
        Path("."),
        Path("Users/Ravi/Documents/Visualising Data/project"),
        Path.home() / "Documents/Visualising Data/project",
    ]
    for folder in search_dirs:
        candidate = folder / filename
        if candidate.exists():
            return candidate
    return None


@st.cache_data(show_spinner=False)
def load_and_merge_csvs(file_list: list[str], numeric_cols: list[str]) -> pd.DataFrame | None:
    frames = []
    for fname in file_list:
        path = find_file(fname)
        if path is not None:
            df = pd.read_csv(path, low_memory=False)
            df = df.rename(
                columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns and v not in df.columns}
            )
            frames.append(df)
            if fname == "global_bleaching_environmental.csv":
                break
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True)
    for col in numeric_cols:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged


@st.cache_data(show_spinner=False)
def load_all_datasets():
    df_global = load_and_merge_csvs(
        GLOBAL_DATA_FILES,
        [
            "Percent_Bleaching",
            "Depth_m",
            "SSTA",
            "SSTA_DHW",
            "Temperature_Mean",
            "Temperature_Maximum",
            "Turbidity",
            "Windspeed",
            "Distance_to_Shore",
            "Cyclone_Frequency",
            "Latitude_Degrees",
            "Longitude_Degrees",
            "Date_Year",
            "Date_Month",
        ],
    )
    df_climate = load_and_merge_csvs(
        CLIMATE_DATA_FILES,
        ["SST (°C)", "pH Level", "Species Observed", "Latitude", "Longitude"],
    )
    if df_climate is not None:
        df_climate["Severity_Clean"] = df_climate["Bleaching Severity"].fillna("None").astype(str)
        sev_map = {"None": 0, "Low": 1, "Medium": 2, "Moderate": 2, "High": 3, "Severe": 4}
        df_climate["Bleaching_Level_Num"] = df_climate["Severity_Clean"].map(sev_map).fillna(0).astype(int)
        if "Marine Heatwave" in df_climate.columns:
            df_climate["Heatwave_Num"] = (
                df_climate["Marine Heatwave"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"]).astype(int)
            )
    return df_global, df_climate


@st.cache_data(show_spinner=False)
def get_global_timeline_data(df_in: pd.DataFrame | None) -> pd.DataFrame | None:
    if df_in is None:
        return None
    valid = df_in.dropna(subset=["Date_Year", "Percent_Bleaching"]).copy()
    valid["Year"] = valid["Date_Year"].astype(int)
    valid = valid[valid["Year"].between(1980, 2020)]
    yearly = (
        valid.groupby("Year")
        .agg(
            surveys=("Percent_Bleaching", "count"),
            mean_bleaching=("Percent_Bleaching", "mean"),
            pct_world_bleached=("Percent_Bleaching", lambda s: (s > 0).mean() * 100.0),
            pct_severe=("Percent_Bleaching", lambda s: (s >= 30).mean() * 100.0),
            mean_ssta=("SSTA", "mean"),
            mean_dhw=("SSTA_DHW", "mean"),
        )
        .reset_index()
    )
    return yearly[yearly["surveys"] >= 15].reset_index(drop=True)


# ------------------------------------------------------------------------------
# SLIDE-MATCHED PALETTE & TYPOGRAPHY (#0C3C78 Royal Ocean + #FFB8C6 Coral Pink)
# ------------------------------------------------------------------------------
PALETTE = {
    "bg_deep": "#092c59",
    "bg_main": "#0c3c78",
    "card": "#10488c",
    "card_alt": "#0d3f7d",
    "border": "#2a69b0",
    "coral_pink": "#ffb8c6",
    "coral_rose": "#d95b75",
    "turtle_teal": "#3fa69b",
    "sand_gold": "#e5be78",
    "lagoon_blue": "#74c2e1",
    "cream": "#fdf6f0",
    "muted_ink": "#b8d4f0",
    "slate": "#647c99",
}

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

html, body {
    background-color: #0c3c78 !important;
    color: #fdf6f0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp {
    background: transparent !important;
    color: #fdf6f0 !important;
}

[data-testid="stHeader"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background: transparent !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    position: relative !important;
    z-index: 2 !important;
    background: transparent !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    max-width: 1440px !important;
    padding: 1.15rem 2rem 2.5rem 2rem !important;
}

/* Illustrated Reef Background Layer matching Title Slide */
.ocean-ambient-bg {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    pointer-events: none;
    z-index: -1;
    overflow: hidden;
    opacity: 0.22;
}
.ocean-ambient-bg svg {
    width: 100%;
    height: 100%;
    display: block;
}

@keyframes floatJelly {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-14px); }
}
@keyframes swimSchool {
    0% { transform: translate3d(-160px, 0, 0); }
    100% { transform: translate3d(110vw, -10px, 0); }
}
@keyframes glideTurtle {
    0% { transform: translate3d(110vw, 0, 0) scaleX(-1); }
    100% { transform: translate3d(-180px, 14px, 0) scaleX(-1); }
}

.jelly-float { animation: floatJelly 7s ease-in-out infinite; }
.school-swim { animation: swimSchool 36s linear infinite; }
.turtle-glide { animation: glideTurtle 46s linear infinite 5s; }

h1 {
    font-family: 'Oswald', sans-serif !important;
    text-transform: uppercase !important;
    letter-spacing: 0.03em !important;
    color: #ffb8c6 !important;
    text-shadow: 3px 3px 0px #d95b75 !important;
    font-size: 2.05rem !important;
    line-height: 1.15 !important;
    margin: 0 !important;
}

h2 {
    font-family: 'Oswald', sans-serif !important;
    text-transform: uppercase !important;
    letter-spacing: 0.02em !important;
    color: #ffb8c6 !important;
    text-shadow: 2px 2px 0px #d95b75 !important;
    font-size: 1.52rem !important;
    line-height: 1.24 !important;
    margin: 0.15rem 0 0.85rem 0 !important;
}

h3, h4 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: #e5be78 !important;
    font-weight: 800 !important;
}

p, label, div, li, span {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.topbar-wrap {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding-bottom: 12px;
    border-bottom: 1px solid #2a69b0;
    margin-bottom: 14px;
}

.topbar-team {
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #d95b75;
    background: rgba(255, 184, 198, 0.14);
    border: 1px solid rgba(255, 184, 198, 0.35);
    padding: 4px 10px;
    border-radius: 6px;
}

.topbar-meta {
    font-size: 0.84rem;
    color: #b8d4f0;
    font-weight: 600;
}

.progress-shell {
    background-color: #10488c;
    border: 1px solid #2a69b0;
    border-radius: 10px;
    padding: 8px 14px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    height: 100%;
}

.progress-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.8rem;
    font-weight: 700;
    color: #fdf6f0;
    margin-bottom: 6px;
}

.progress-track {
    width: 100%;
    height: 7px;
    background-color: #092c59;
    border-radius: 4px;
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    background-color: #ffb8c6;
    border-radius: 4px;
    transition: width 0.25s ease;
}

.chapter-kicker {
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #e5be78;
    margin-top: 8px;
}

div[data-testid="stMetric"] {
    background-color: #10488c !important;
    border: 1px solid #2a69b0 !important;
    border-radius: 10px !important;
    padding: 12px 16px !important;
}

div[data-testid="stMetricValue"] {
    color: #ffb8c6 !important;
    font-size: 1.55rem !important;
    font-weight: 800 !important;
}

div[data-testid="stMetricLabel"] {
    color: #b8d4f0 !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
}

div[data-testid="stPlotlyChart"] {
    background-color: #10488c !important;
    border: 1px solid #2a69b0 !important;
    border-radius: 10px !important;
    padding: 4px !important;
}

.stButton > button {
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.86rem !important;
    font-weight: 700 !important;
    border: 1px solid #2a69b0 !important;
    background-color: #10488c !important;
    color: #fdf6f0 !important;
    padding: 0.55rem 0.85rem !important;
}

.stButton > button:hover {
    background-color: #1659a8 !important;
    border-color: #ffb8c6 !important;
}

.stButton > button[kind="primary"] {
    background-color: #ffb8c6 !important;
    color: #092c59 !important;
    border-color: #ffb8c6 !important;
    font-weight: 800 !important;
}

.stButton > button[kind="primary"]:hover {
    background-color: #ffcdd7 !important;
}

.sim-panel {
    background-color: #10488c;
    border: 1px solid #2a69b0;
    border-radius: 10px;
    padding: 16px 18px;
}

.badge-safe, .badge-warn, .badge-danger {
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 0.76rem;
    font-weight: 700;
    display: inline-block;
    margin: 0 0 8px 0;
}
.badge-safe { background-color: rgba(63, 166, 155, 0.22); border: 1px solid #3fa69b; color: #8be0d6; }
.badge-warn { background-color: rgba(229, 190, 120, 0.22); border: 1px solid #e5be78; color: #f5dba8; }
.badge-danger { background-color: rgba(217, 91, 117, 0.24); border: 1px solid #d95b75; color: #ffb8c6; }

div[data-testid="stExpander"] {
    background-color: #10488c !important;
    border: 1px solid #2a69b0 !important;
    border-radius: 10px !important;
    margin-top: 10px !important;
}
</style>

<div class="ocean-ambient-bg" aria-hidden="true">
  <svg viewBox="0 0 1440 900" preserveAspectRatio="none">
    <path d="M0,760 Q320,710 720,755 T1440,730 L1440,900 L0,900 Z" fill="#092c59"/>
    <g class="jelly-float" transform="translate(260, 130)">
      <path d="M-24,0 C-24,-24 24,-24 24,0 Z" fill="#e5be78"/>
      <path d="M-14,0 Q-18,22 -12,38 M-4,0 Q-2,24 -6,42 M6,0 Q8,22 4,38 M14,0 Q18,20 14,35" stroke="#e5be78" stroke-width="2.2" fill="none"/>
    </g>
    <g class="jelly-float" transform="translate(1140, 160)">
      <path d="M-20,0 C-20,-20 20,-20 20,0 Z" fill="#e5be78"/>
      <path d="M-10,0 Q-14,18 -9,32 M0,0 Q2,20 -2,34 M10,0 Q14,18 10,30" stroke="#e5be78" stroke-width="2" fill="none"/>
    </g>
    <g class="school-swim" transform="translate(0, 190)">
      <ellipse cx="40" cy="0" rx="22" ry="8" fill="#b8d4f0"/><polygon points="18,0 6,-7 9,0 6,7" fill="#b8d4f0"/>
      <ellipse cx="95" cy="24" rx="20" ry="7.5" fill="#fdf6f0"/><polygon points="75,24 64,18 67,24 64,30" fill="#fdf6f0"/>
      <ellipse cx="145" cy="-12" rx="21" ry="8" fill="#b8d4f0"/><polygon points="124,-12 112,-18 115,-12 112,-6" fill="#b8d4f0"/>
    </g>
    <g class="turtle-glide" transform="translate(0, 650)">
      <ellipse cx="0" cy="0" rx="46" ry="25" fill="#3fa69b" stroke="#74c2e1" stroke-width="2.5"/>
      <circle cx="52" cy="0" r="12" fill="#3fa69b"/>
      <path d="M12,-22 L28,-44 M12,22 L28,44" stroke="#3fa69b" stroke-width="8" stroke-linecap="round"/>
    </g>
    <path d="M85,900 L85,740 Q70,690 52,650 M85,780 Q112,730 128,685" stroke="#d95b75" stroke-width="14" stroke-linecap="round" fill="none"/>
    <path d="M1340,900 L1340,710 Q1315,650 1295,600 M1340,760 Q1372,710 1390,660" stroke="#d95b75" stroke-width="15" stroke-linecap="round" fill="none"/>
  </svg>
</div>
""",
    unsafe_allow_html=True,
)

AXIS_STYLE = dict(
    gridcolor="rgba(184, 212, 240, 0.14)",
    zerolinecolor="rgba(184, 212, 240, 0.22)",
    linecolor="rgba(184, 212, 240, 0.28)",
    tickfont=dict(size=12, color="#b8d4f0"),
    title_font=dict(size=13, color="#fdf6f0"),
)


def make_layout(**overrides):
    base = dict(
        template="plotly_dark",
        paper_bgcolor="#10488c",
        plot_bgcolor="#092c59",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#fdf6f0", size=12),
        margin=dict(l=60, r=40, t=78, b=52),
        hoverlabel=dict(bgcolor="#092c59", bordercolor="#ffb8c6", font=dict(size=12, color="#fdf6f0")),
    )
    base.update(overrides)
    return base


def chapter_heading(kicker: str, title: str):
    st.markdown(
        f'<div><div class="chapter-kicker">{kicker}</div><h2>{title}</h2></div>',
        unsafe_allow_html=True,
    )


def takeaway_dropdown(text: str):
    with st.expander("See Key Takeaway", expanded=False):
        st.markdown(text)


# ------------------------------------------------------------------------------
# INTERACTIVE HTML/SVG TANKS (0–100% CARIBBEAN TROPHIC NETWORK + TIMELINE/SIM)
# ------------------------------------------------------------------------------
def render_reef_network_tank():
    """
    Conceptual Interactive SVG Caribbean Reef Food Web + 0-100% Bleaching Cascade Simulation.
    """
    html_code = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8" />
      <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          background: transparent;
          font-family: 'Montserrat', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          color: #ffffff;
          overflow-x: hidden;
        }
        .sim-card {
          background: #0c3c78;
          border: 1px solid rgba(168, 205, 224, 0.28);
          border-radius: 16px;
          overflow: hidden;
          box-shadow: 0 12px 32px rgba(5, 25, 55, 0.45);
        }
        .tank-wrap {
          position: relative;
          width: 100%;
          background: linear-gradient(180deg, #124b94 0%, #0c3c78 52%, #092c59 100%);
        }
        svg#reef-web-svg {
          width: 100%;
          height: auto;
          display: block;
          user-select: none;
        }
        .hud-top {
          position: absolute;
          top: 14px;
          left: 16px;
          right: 16px;
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 12px;
          pointer-events: none;
          z-index: 10;
        }
        .hud-panel {
          background: rgba(9, 44, 89, 0.90);
          border: 1px solid rgba(168, 205, 224, 0.28);
          border-radius: 12px;
          padding: 10px 14px;
          backdrop-filter: blur(8px);
          pointer-events: auto;
          box-shadow: 0 6px 18px rgba(4, 20, 44, 0.35);
        }
        .legend-header {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 12px;
          font-size: 12px;
          color: #eef5fc;
        }
        .legend-title {
          font-weight: 800;
          color: #ffffff;
          font-size: 13px;
        }
        .legend-item {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          font-weight: 600;
          color: #d6e7f7;
        }
        .dot {
          width: 9px;
          height: 9px;
          border-radius: 50%;
          display: inline-block;
        }
        .source-sub {
          margin-top: 4px;
          font-size: 11px;
          color: #a8cde0;
          font-weight: 600;
        }
        .toggle-btn {
          background: rgba(20, 82, 158, 0.65);
          color: #ffb8c6;
          border: 1px solid rgba(255, 184, 198, 0.55);
          border-radius: 8px;
          padding: 4px 11px;
          font-size: 11px;
          font-weight: 700;
          cursor: pointer;
          margin-left: 8px;
          transition: all 0.2s ease;
        }
        .toggle-btn:hover {
          background: #ffb8c6;
          color: #092c59;
        }
        .status-pill {
          text-align: right;
          min-width: 210px;
        }
        .status-main {
          font-size: 13px;
          font-weight: 800;
          color: #ffb8c6;
        }
        .status-sub {
          font-size: 11px;
          font-weight: 600;
          color: #d6e7f7;
          margin-top: 3px;
        }
        .controls-panel {
          background: #092c59;
          border-top: 1px solid rgba(168, 205, 224, 0.22);
          padding: 14px 18px 18px 18px;
        }
        .narrative-banner {
          text-align: center;
          font-size: 13px;
          font-weight: 700;
          color: #ffffff;
          margin-bottom: 12px;
        }
        .slider-row {
          display: flex;
          align-items: center;
          gap: 14px;
          margin-bottom: 12px;
        }
        .play-btn {
          background: #ffb8c6;
          color: #092c59;
          border: none;
          border-radius: 999px;
          padding: 7px 16px;
          font-size: 12px;
          font-weight: 800;
          cursor: pointer;
          white-space: nowrap;
          box-shadow: 0 3px 10px rgba(255, 184, 198, 0.3);
          transition: transform 0.15s ease, background 0.2s ease;
        }
        .play-btn:hover {
          background: #ffc9d4;
          transform: translateY(-1px);
        }
        .slider-label {
          font-size: 12px;
          font-weight: 700;
          color: #a8cde0;
          white-space: nowrap;
        }
        input[type="range"]#bleach-slider {
          flex: 1;
          -webkit-appearance: none;
          appearance: none;
          height: 6px;
          border-radius: 999px;
          background: linear-gradient(90deg, #3fa69b 0%, #e5be78 45%, #d95b75 78%, #f8fafc 100%);
          outline: none;
          cursor: pointer;
        }
        input[type="range"]#bleach-slider::-webkit-slider-thumb {
          -webkit-appearance: none;
          appearance: none;
          width: 18px;
          height: 18px;
          border-radius: 50%;
          background: #ffb8c6;
          border: 2.5px solid #ffffff;
          box-shadow: 0 0 8px rgba(0,0,0,0.4);
          cursor: pointer;
        }
        .dhw-readout {
          font-size: 13px;
          font-weight: 800;
          color: #e5be78;
          white-space: nowrap;
        }
        .preset-row {
          display: flex;
          justify-content: space-between;
          align-items: center;
          flex-wrap: wrap;
          gap: 10px;
          margin-bottom: 14px;
        }
        .preset-group {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 7px;
        }
        .preset-title {
          font-size: 11px;
          font-weight: 700;
          color: #a8cde0;
          margin-right: 4px;
        }
        .preset-btn {
          background: rgba(18, 75, 148, 0.45);
          color: #eef5fc;
          border: 1px solid rgba(168, 205, 224, 0.30);
          border-radius: 8px;
          padding: 5px 11px;
          font-size: 11px;
          font-weight: 700;
          cursor: pointer;
          transition: all 0.15s ease;
        }
        .preset-btn:hover, .preset-btn.active {
          background: #14529e;
          border-color: #ffb8c6;
          color: #ffb8c6;
        }
        .hint-text {
          font-size: 11px;
          color: #a8cde0;
          font-weight: 600;
        }
        .kpi-grid {
          display: grid;
          grid-template-columns: repeat(4, 1fr);
          gap: 10px;
        }
        .kpi-box {
          background: rgba(12, 60, 120, 0.55);
          border: 1px solid rgba(168, 205, 224, 0.22);
          border-radius: 10px;
          padding: 9px 12px;
        }
        .kpi-label {
          font-size: 10px;
          font-weight: 700;
          letter-spacing: 0.05em;
          color: #a8cde0;
          text-transform: uppercase;
        }
        .kpi-val {
          font-size: 16px;
          font-weight: 800;
          color: #ffffff;
          margin-top: 2px;
        }
        .tier-label {
          font-size: 11px;
          font-weight: 800;
          fill: #a8cde0;
          letter-spacing: 0.02em;
        }
        .node-label {
          font-size: 9.5px;
          font-weight: 700;
          fill: #eef5fc;
          text-anchor: middle;
          pointer-events: none;
        }
        .benthic-label {
          font-size: 10.5px;
          font-weight: 800;
          fill: #ffffff;
          text-anchor: middle;
          pointer-events: none;
        }
        .species-node {
          cursor: pointer;
          transition: opacity 0.25s ease, filter 0.25s ease;
        }
        .web-link {
          transition: stroke 0.25s ease, stroke-opacity 0.25s ease, stroke-width 0.2s ease;
        }
      </style>
    </head>
    <body>
      <div class="sim-card">
        <div class="tank-wrap">
          <div class="hud-top">
            <div class="hud-panel" id="legend-box">
              <div class="legend-header">
                <span class="legend-title">Conceptual Food-Web Legend</span>
                <span id="legend-details" style="display:inline-flex; flex-wrap:wrap; gap:10px; align-items:center;">
                  <span class="legend-item"><span style="border-bottom:2px dashed #ffb8c6; width:14px; display:inline-block;"></span> Direct: Eats reef builder</span>
                  <span class="legend-item"><span style="border-bottom:2px dotted #a8cde0; width:14px; display:inline-block;"></span> Indirect: Eats prey</span>
                  <span class="legend-item"><span class="dot" style="background:#d95b75;"></span> Corals</span>
                  <span class="legend-item"><span class="dot" style="background:#9b87f5;"></span> Sea Fans</span>
                  <span class="legend-item"><span class="dot" style="background:#e59838;"></span> Sponges</span>
                  <span class="legend-item"><span class="dot" style="background:#3fa69b;"></span> Algae</span>
                  <span class="legend-item"><span class="dot" style="background:#68b684;"></span> Seagrass</span>
                </span>
                <button class="toggle-btn" id="toggle-legend-btn" onclick="toggleLegend()">Hide</button>
              </div>
              <div class="source-sub" id="legend-source">
                Conceptual Ecological Cascade Model (37 representative Caribbean reef guilds across 4 trophic levels)
              </div>
            </div>

            <div class="hud-panel status-pill">
              <div class="status-main" id="hud-status-title">Living Reef: 100% Connected</div>
              <div class="status-sub" id="hud-status-sub">All 37 guilds active</div>
            </div>
          </div>

          <svg id="reef-web-svg" viewBox="0 0 1160 540" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="deepWaterGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#14529e"/>
                <stop offset="32%" stop-color="#0e4385"/>
                <stop offset="72%" stop-color="#0b366d"/>
                <stop offset="100%" stop-color="#082852"/>
              </linearGradient>
              <linearGradient id="waterBandMid" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#195eb3" stop-opacity="0.32"/>
                <stop offset="100%" stop-color="#092c59" stop-opacity="0.05"/>
              </linearGradient>
              <linearGradient id="sandBedGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#e5be78"/>
                <stop offset="100%" stop-color="#c49a52"/>
              </linearGradient>
              <linearGradient id="moundGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#b89254"/>
                <stop offset="100%" stop-color="#8c6b37"/>
              </linearGradient>
            </defs>

            <rect x="0" y="0" width="1160" height="540" fill="url(#deepWaterGrad)"/>
            <path d="M0,125 Q290,105 580,125 T1160,125 L1160,340 L0,340 Z" fill="url(#waterBandMid)"/>
            <path d="M0,255 Q340,235 680,255 T1160,255 L1160,480 L0,480 Z" fill="#072247" opacity="0.45"/>

            <g fill="#a8cde0" opacity="0.22">
              <circle cx="145" cy="180" r="3"/>
              <circle cx="430" cy="145" r="2.5"/>
              <circle cx="790" cy="165" r="3.5"/>
              <circle cx="965" cy="215" r="2.5"/>
              <circle cx="620" cy="310" r="2.5"/>
              <circle cx="265" cy="335" r="3"/>
            </g>

            <text x="275" y="92" class="tier-label">Apex and Pelagic Predators (TL 3.5–4.2)</text>
            <text x="275" y="185" class="tier-label">Mid-Trophic Reef Predators (TL 3.2–3.7)</text>
            <text x="275" y="276" class="tier-label">Reef Herbivores, Omnivores and Turtles (TL 2.0–3.1)</text>
            <text x="275" y="365" class="tier-label">Benthic Invertebrates and Specialists (TL 2.0–2.7)</text>

            <g id="links-layer"></g>

            <path d="M0,492 Q290,478 580,490 T1160,484 L1160,540 L0,540 Z" fill="url(#sandBedGrad)"/>
            <path d="M452,492 Q580,432 710,492 Z" fill="url(#moundGrad)"/>

            <g id="benthic-layer"></g>
            <g id="nodes-layer"></g>
          </svg>
        </div>

        <div class="controls-panel">
          <div class="narrative-banner" id="narrative-text">
            0% Bleached (0.0 DHW): Healthy reef — calcifying corals and seagrasses anchor all 37 guilds.
          </div>

          <div class="slider-row">
            <button class="play-btn" id="play-btn" onclick="toggleAutoPlay()">Play Auto-Cycle</button>
            <span class="slider-label">Simulated Bleaching (0–100%):</span>
            <input type="range" id="bleach-slider" min="0" max="100" value="0" oninput="onSliderInput(this.value)"/>
            <span class="dhw-readout" id="dhw-readout">0% (~0.0 DHW)</span>
          </div>

          <div class="preset-row">
            <div class="preset-group">
              <span class="preset-title">Jump to Stage:</span>
              <button class="preset-btn active" data-val="0" onclick="setBleaching(0)">0% Healthy</button>
              <button class="preset-btn" data-val="25" onclick="setBleaching(25)">25% Early Stress</button>
              <button class="preset-btn" data-val="50" onclick="setBleaching(50)">50% Algal Shift</button>
              <button class="preset-btn" data-val="75" onclick="setBleaching(75)">75% Severe Bleaching</button>
              <button class="preset-btn" data-val="100" onclick="setBleaching(100)">100% Reef Collapse</button>
            </div>
            <div class="hint-text">
              Hover any species/coral to trace food web &bull; Click species to cut/restore links
            </div>
          </div>

          <div class="kpi-grid">
            <div class="kpi-box">
              <div class="kpi-label">Simulated Bleaching</div>
              <div class="kpi-val" id="kpi-bleach" style="color:#ffb8c6;">0%</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Est. Thermal Stress</div>
              <div class="kpi-val" id="kpi-dhw" style="color:#e5be78;">0.0 DHW</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Surviving Guilds</div>
              <div class="kpi-val" id="kpi-guilds" style="color:#3fa69b;">37 / 37 (100%)</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Intact Trophic Links</div>
              <div class="kpi-val" id="kpi-links" style="color:#a8cde0;">100%</div>
            </div>
          </div>
        </div>
      </div>

      <script>
        const BENTHIC = [
          { id: "seagrass", name: "Seagrasses", x: 405, y: 478, threshold: 92, color: "#68b684" },
          { id: "sponges", name: "Sponges", x: 486, y: 472, threshold: 88, color: "#e59838" },
          { id: "corals", name: "Stony Corals", x: 542, y: 468, threshold: 30, color: "#d95b75" },
          { id: "algae", name: "Algae / Turf", x: 598, y: 468, threshold: 105, color: "#3fa69b" },
          { id: "seafans", name: "Sea Fans", x: 652, y: 472, threshold: 62, color: "#9b87f5" }
        ];

        const SPECIES = [
          { id: "nurse_shark", name: "Nurse Shark", tier: 1, x: 325, y: 118, threshold: 78, color: "#9fb3c8", shape: "shark", prey: ["french_grunt", "squirrelfish", "octopus", "lobster"] },
          { id: "amberjack", name: "Amberjack", tier: 1, x: 430, y: 132, threshold: 74, color: "#8fb8de", shape: "fish", prey: ["squirrelfish", "damselfish", "blenny"] },
          { id: "reef_snapper", name: "Reef Snapper", tier: 1, x: 525, y: 118, threshold: 70, color: "#e07a7a", shape: "fish", prey: ["french_grunt", "blenny", "lobster", "shrimp"] },
          { id: "barracuda", name: "Great Barracuda", tier: 1, x: 635, y: 130, threshold: 76, color: "#b8c7d9", shape: "barracuda", prey: ["wrasse", "parrotfish", "damselfish"] },
          { id: "grouper", name: "Nassau Grouper", tier: 1, x: 735, y: 118, threshold: 68, color: "#d4a373", shape: "fish", prey: ["squirrelfish", "hogfish", "octopus", "lobster"] },
          { id: "reef_shark", name: "Caribbean Reef Shark", tier: 1, x: 840, y: 132, threshold: 82, color: "#8ea4bd", shape: "shark", prey: ["wrasse", "moray", "eagle_ray", "parrotfish"] },

          { id: "french_grunt", name: "French Grunt", tier: 2, x: 300, y: 210, threshold: 62, color: "#e5be78", shape: "fish", prey: ["polychaete", "urchin", "shrimp"] },
          { id: "squirrelfish", name: "Squirrelfish", tier: 2, x: 365, y: 224, threshold: 60, color: "#e06d6d", shape: "fish", prey: ["polychaete", "lobster", "shrimp"] },
          { id: "wrasse", name: "Reef Wrasse", tier: 2, x: 425, y: 210, threshold: 58, color: "#6ba4d9", shape: "fish", prey: ["urchin", "gastropod", "corallivore_snail"] },
          { id: "octopus", name: "Caribbean Reef Octopus", tier: 2, x: 488, y: 224, threshold: 64, color: "#c97b9c", shape: "octopus", prey: ["gastropod", "lobster", "shrimp"] },
          { id: "squid", name: "Caribbean Reef Squid", tier: 2, x: 552, y: 210, threshold: 66, color: "#9b87f5", shape: "squid", prey: ["blenny", "shrimp"] },
          { id: "hogfish", name: "Hogfish", tier: 2, x: 615, y: 224, threshold: 56, color: "#d9826c", shape: "fish", prey: ["urchin", "gastropod", "corallivore_snail"] },
          { id: "moray", name: "Moray Eel", tier: 2, x: 675, y: 210, threshold: 65, color: "#84b582", shape: "eel", prey: ["octopus", "damselfish", "lobster"] },
          { id: "eagle_ray", name: "Spotted Eagle Ray", tier: 2, x: 738, y: 224, threshold: 70, color: "#7aa6d6", shape: "ray", prey: ["gastropod", "lobster", "seagrass"] },
          { id: "trumpetfish", name: "Trumpetfish", tier: 2, x: 800, y: 210, threshold: 58, color: "#c9b37e", shape: "barracuda", prey: ["damselfish", "blenny", "shrimp"] },
          { id: "red_hind", name: "Red Hind", tier: 2, x: 865, y: 224, threshold: 62, color: "#d96b6b", shape: "fish", prey: ["lobster", "shrimp", "blenny"] },

          { id: "green_turtle", name: "Green Sea Turtle", tier: 3, x: 300, y: 300, threshold: 84, color: "#68b684", shape: "turtle", prey: ["seagrass", "algae"] },
          { id: "filefish", name: "Filefish", tier: 3, x: 352, y: 314, threshold: 48, color: "#9ec488", shape: "fish", prey: ["seafans", "algae", "sponges"] },
          { id: "cowfish", name: "Cowfish", tier: 3, x: 404, y: 300, threshold: 52, color: "#d4c36a", shape: "fish", prey: ["sponges", "algae", "seagrass"] },
          { id: "trunkfish", name: "Trunkfish", tier: 3, x: 456, y: 314, threshold: 54, color: "#c9ba7a", shape: "fish", prey: ["polychaete", "sponges", "seagrass"] },
          { id: "angelfish", name: "Angelfish", tier: 3, x: 508, y: 300, threshold: 46, color: "#e5be78", shape: "angel", prey: ["sponges", "corals", "algae"] },
          { id: "triggerfish", name: "Triggerfish", tier: 3, x: 560, y: 314, threshold: 55, color: "#8994c9", shape: "fish", prey: ["urchin", "corals", "algae"] },
          { id: "parrotfish", name: "Parrotfish", tier: 3, x: 612, y: 300, threshold: 58, color: "#3fa69b", shape: "fish", prey: ["algae", "corals"] },
          { id: "butterflyfish", name: "Butterflyfish", tier: 3, x: 664, y: 314, threshold: 34, color: "#f2c94c", shape: "angel", prey: ["corals", "seafans"] },
          { id: "damselfish", name: "Damselfish", tier: 3, x: 716, y: 300, threshold: 44, color: "#569cd6", shape: "fish", prey: ["algae", "corals"] },
          { id: "blenny", name: "Blenny", tier: 3, x: 768, y: 314, threshold: 50, color: "#8ab4d8", shape: "fish", prey: ["algae", "polychaete"] },
          { id: "sergeant_major", name: "Sergeant Major", tier: 3, x: 820, y: 300, threshold: 52, color: "#e0b85c", shape: "fish", prey: ["algae", "corals"] },
          { id: "hawksbill", name: "Hawksbill Turtle", tier: 3, x: 872, y: 314, threshold: 76, color: "#7cc47f", shape: "turtle", prey: ["sponges", "corals"] },

          { id: "polychaete", name: "Corallivorous Polychaete", tier: 4, x: 300, y: 392, threshold: 38, color: "#c98bb8", shape: "worm", prey: ["corals"] },
          { id: "urchin", name: "Diadema Urchin", tier: 4, x: 372, y: 406, threshold: 68, color: "#9b87f5", shape: "urchin", prey: ["algae", "seagrass"] },
          { id: "pencil_urchin", name: "Pencil Urchin", tier: 4, x: 444, y: 392, threshold: 52, color: "#b59e6b", shape: "urchin", prey: ["corals", "algae"] },
          { id: "nudibranch", name: "Spongivorous Nudibranch", tier: 4, x: 516, y: 406, threshold: 58, color: "#d4b483", shape: "slug", prey: ["sponges"] },
          { id: "gastropod", name: "Omnivorous Gastropod", tier: 4, x: 588, y: 392, threshold: 62, color: "#a8c49a", shape: "snail", prey: ["algae", "seagrass"] },
          { id: "corallivore_snail", name: "Corallivorous Snail", tier: 4, x: 660, y: 406, threshold: 32, color: "#d96b82", shape: "snail", prey: ["corals"] },
          { id: "gorgonian_snail", name: "Gorgonian Snail", tier: 4, x: 732, y: 392, threshold: 56, color: "#b39ddb", shape: "snail", prey: ["seafans"] },
          { id: "lobster", name: "Coral Macrocrustacean", tier: 4, x: 804, y: 406, threshold: 48, color: "#e07a5f", shape: "crab", prey: ["corals", "algae", "gastropod"] },
          { id: "shrimp", name: "Cleaner Shrimp", tier: 4, x: 876, y: 392, threshold: 45, color: "#f48fb1", shape: "shrimp", prey: ["corals", "sponges"] }
        ];

        const benthicIds = new Set(BENTHIC.map(b => b.id));
        const nodeMap = {};
        BENTHIC.forEach(b => nodeMap[b.id] = b);
        SPECIES.forEach(s => nodeMap[s.id] = s);

        const LINKS = [];
        SPECIES.forEach(sp => {
          sp.prey.forEach(preyId => {
            if (nodeMap[preyId]) {
              LINKS.push({
                id: `${sp.id}->${preyId}`,
                source: sp.id,
                target: preyId,
                isDirectBenthic: benthicIds.has(preyId)
              });
            }
          });
        });

        let bleachingPct = 0;
        let hoveredNode = null;
        const disabledNodes = new Set();
        let autoTimer = null;

        function buildSpeciesGlyph(sp) {
          const c = sp.color;
          switch (sp.shape) {
            case "shark":
              return `<path d="M-24,2 Q-8,-8 12,-2 L24,-8 L20,2 L25,9 L11,5 Q-8,9 -24,2 Z M-4,-4 L2,-13 L6,-3 Z" fill="${c}" stroke="#092c59" stroke-width="1.1"/>`;
            case "barracuda":
              return `<path d="M-26,0 L18,-3 L26,-7 L23,0 L26,7 L18,3 Z" fill="${c}" stroke="#092c59" stroke-width="1"/>`;
            case "octopus":
              return `<ellipse cx="0" cy="-4" rx="8" ry="9" fill="${c}" stroke="#092c59" stroke-width="1"/><path d="M-7,3 Q-10,12 -6,14 M-3,4 Q-4,13 -1,15 M2,4 Q3,13 1,15 M6,3 Q10,12 7,14" stroke="${c}" stroke-width="2.4" fill="none" stroke-linecap="round"/>`;
            case "squid":
              return `<polygon points="0,-14 -8,-3 8,-3" fill="${c}" stroke="#092c59" stroke-width="1"/><rect x="-6" y="-3" width="12" height="8" rx="3" fill="${c}"/><path d="M-5,5 L-7,14 M-2,5 L-2,15 M2,5 L2,15 M5,5 L7,14" stroke="${c}" stroke-width="2" stroke-linecap="round"/>`;
            case "eel":
              return `<path d="M-22,2 Q-12,-6 -2,2 T18,2 Q22,0 24,2 Q21,5 17,4 Q7,10 -3,4 T-22,2 Z" fill="${c}" stroke="#092c59" stroke-width="1"/>`;
            case "ray":
              return `<polygon points="0,-10 18,2 0,7 -18,2" fill="${c}" stroke="#092c59" stroke-width="1"/><line x1="0" y1="7" x2="4" y2="16" stroke="${c}" stroke-width="2"/>`;
            case "turtle":
              return `<ellipse cx="0" cy="0" rx="11" ry="8" fill="${c}" stroke="#092c59" stroke-width="1.1"/><circle cx="-13" cy="-1" r="3.5" fill="${c}"/><path d="M-6,-7 L-11,-13 M5,-7 L10,-12 M-6,7 L-10,12 M5,7 L9,12" stroke="${c}" stroke-width="2.6" stroke-linecap="round"/>`;
            case "angel":
              return `<polygon points="-13,0 0,-13 12,0 0,13" fill="${c}" stroke="#092c59" stroke-width="1"/><polygon points="10,0 17,-6 17,6" fill="${c}"/><line x1="-2" y1="-10" x2="-2" y2="10" stroke="#092c59" stroke-width="1.5"/>`;
            case "urchin":
              return `<circle cx="0" cy="0" r="6" fill="${c}"/><g stroke="${c}" stroke-width="1.6"><line x1="0" y1="-11" x2="0" y2="11"/><line x1="-11" y1="0" x2="11" y2="0"/><line x1="-8" y1="-8" x2="8" y2="8"/><line x1="-8" y1="8" x2="8" y2="-8"/></g>`;
            case "snail":
              return `<path d="M-11,5 Q0,8 12,4 Q8,0 -10,2 Z" fill="#e5be78"/><circle cx="0" cy="-1" r="6.5" fill="${c}" stroke="#092c59" stroke-width="1"/>`;
            case "slug":
            case "worm":
              return `<path d="M-13,3 Q-5,-5 3,2 T14,1" stroke="${c}" stroke-width="5.5" fill="none" stroke-linecap="round"/>`;
            case "crab":
            case "shrimp":
              return `<ellipse cx="0" cy="1" rx="9" ry="5.5" fill="${c}" stroke="#092c59" stroke-width="1"/><path d="M-9,-1 L-15,-6 M9,-1 L15,-6 M-7,5 L-11,10 M7,5 L11,10" stroke="${c}" stroke-width="2" stroke-linecap="round"/>`;
            default:
              return `<ellipse cx="-2" cy="0" rx="13" ry="7" fill="${c}" stroke="#092c59" stroke-width="1.1"/><polygon points="10,0 18,-6 18,6" fill="${c}" stroke="#092c59" stroke-width="1"/><circle cx="-8" cy="-2" r="1.4" fill="#092c59"/>`;
          }
        }

        function initScene() {
          const linksLayer = document.getElementById("links-layer");
          const benthicLayer = document.getElementById("benthic-layer");
          const nodesLayer = document.getElementById("nodes-layer");

          LINKS.forEach(lk => {
            const s = nodeMap[lk.source];
            const t = nodeMap[lk.target];
            const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
            line.setAttribute("id", `link-${lk.id}`);
            line.setAttribute("class", "web-link");
            line.setAttribute("x1", s.x);
            line.setAttribute("y1", s.y + 6);
            line.setAttribute("x2", t.x);
            line.setAttribute("y2", t.y - 6);
            line.setAttribute("stroke", lk.isDirectBenthic ? "#ffb8c6" : "#a8cde0");
            line.setAttribute("stroke-opacity", lk.isDirectBenthic ? "0.28" : "0.20");
            line.setAttribute("stroke-width", "1.2");
            line.setAttribute("stroke-dasharray", lk.isDirectBenthic ? "4,3" : "2,3");
            linksLayer.appendChild(line);
          });

          benthicLayer.innerHTML = `
            <g id="node-seagrass" class="species-node" transform="translate(405, 488)">
              <path d="M-38,0 Q-42,-28 -34,-50 M-28,0 Q-24,-34 -30,-56 M-18,0 Q-22,-30 -14,-52 M-8,0 Q-4,-36 -10,-58 M2,0 Q-2,-28 6,-48 M12,0 Q16,-34 10,-55 M24,0 Q20,-26 28,-46"
                    stroke="#68b684" stroke-width="3.2" fill="none" stroke-linecap="round"/>
              <text x="0" y="22" class="benthic-label">Seagrasses</text>
            </g>
            <g id="seagrass-right-meadow" transform="translate(795, 486)">
              <path d="M-45,0 Q-48,-24 -42,-44 M-35,0 Q-31,-30 -37,-48 M15,0 Q12,-28 18,-48 M26,0 Q30,-32 24,-52 M55,0 Q52,-26 58,-46 M66,0 Q70,-30 64,-50"
                    stroke="#68b684" stroke-width="3" fill="none" stroke-linecap="round" opacity="0.88"/>
            </g>

            <g id="node-sponges" class="species-node" transform="translate(486, 484)">
              <rect x="-15" y="-26" width="12" height="26" rx="3" fill="#e59838"/>
              <ellipse cx="-9" cy="-26" rx="6" ry="2.2" fill="#092c59"/>
              <rect x="1" y="-19" width="11" height="19" rx="3" fill="#f0ad4e"/>
              <ellipse cx="6.5" cy="-19" rx="5.5" ry="2" fill="#092c59"/>
              <text x="0" y="26" class="benthic-label">Sponges</text>
            </g>

            <g id="node-corals" class="species-node" transform="translate(542, 480)">
              <path id="coral-brain" d="M-26,0 A20,18 0 0,1 14,0 Z" fill="#d95b75"/>
              <path id="coral-stag" d="M2,0 L2,-28 M2,-14 L-10,-25 M2,-18 L14,-29 M14,-29 L19,-37 M-10,-25 L-15,-34"
                    stroke="#ffb8c6" stroke-width="4.5" stroke-linecap="round" fill="none"/>
              <text x="0" y="30" class="benthic-label">Stony Corals</text>
            </g>

            <g id="node-algae" class="species-node" transform="translate(598, 480)">
              <path id="algae-tuft" d="M-16,0 Q-20,-18 -12,-28 Q-6,-15 -2,0 Q2,-22 10,-30 Q16,-16 14,0 Z"
                    fill="#3fa69b" opacity="0.88"/>
              <text x="0" y="30" class="benthic-label">Algae / Turf</text>
            </g>

            <g id="node-seafans" class="species-node" transform="translate(652, 482)">
              <path d="M0,0 L0,-32 M0,-10 Q-14,-16 -16,-28 M0,-16 Q14,-20 16,-32 M0,-22 Q-10,-28 -10,-36 M0,-25 Q10,-30 10,-38"
                    stroke="#9b87f5" stroke-width="3" fill="none" stroke-linecap="round"/>
              <text x="0" y="28" class="benthic-label">Sea Fans</text>
            </g>
          `;

          BENTHIC.forEach(b => {
            const el = document.getElementById(`node-${b.id}`);
            el.addEventListener("mouseenter", () => { hoveredNode = b.id; updateVisuals(); });
            el.addEventListener("mouseleave", () => { hoveredNode = null; updateVisuals(); });
            el.addEventListener("click", () => toggleNodeManual(b.id));
          });

          SPECIES.forEach(sp => {
            const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
            g.setAttribute("id", `node-${sp.id}`);
            g.setAttribute("class", "species-node");
            g.setAttribute("transform", `translate(${sp.x}, ${sp.y})`);
            g.innerHTML = `${buildSpeciesGlyph(sp)}<text x="0" y="22" class="node-label">${sp.name}</text>`;
            g.addEventListener("mouseenter", () => { hoveredNode = sp.id; updateVisuals(); });
            g.addEventListener("mouseleave", () => { hoveredNode = null; updateVisuals(); });
            g.addEventListener("click", () => toggleNodeManual(sp.id));
            nodesLayer.appendChild(g);
          });

          updateVisuals();
        }

        function toggleNodeManual(id) {
          if (disabledNodes.has(id)) {
            disabledNodes.delete(id);
          } else {
            disabledNodes.add(id);
          }
          updateVisuals();
        }

        function isNodeAlive(node) {
          if (disabledNodes.has(node.id)) return false;
          if (node.id === "algae") return true;
          return bleachingPct < node.threshold;
        }

        function updateVisuals() {
          const dhw = (bleachingPct * 0.16).toFixed(1);
          document.getElementById("dhw-readout").textContent = `${bleachingPct}% (~${dhw} DHW)`;
          document.getElementById("kpi-bleach").textContent = `${bleachingPct}%`;
          document.getElementById("kpi-dhw").textContent = `~${dhw} DHW`;

          const coralEl = document.getElementById("node-corals");
          const brainEl = document.getElementById("coral-brain");
          const stagEl = document.getElementById("coral-stag");
          const algaeTuft = document.getElementById("algae-tuft");

          if (bleachingPct >= 30 || disabledNodes.has("corals")) {
            brainEl.setAttribute("fill", "#e2e8f0");
            stagEl.setAttribute("stroke", "#f8fafc");
            coralEl.style.opacity = bleachingPct >= 75 ? "0.45" : "0.85";
          } else if (bleachingPct >= 15) {
            brainEl.setAttribute("fill", "#f3a6b8");
            stagEl.setAttribute("stroke", "#ffdce3");
            coralEl.style.opacity = "1";
          } else {
            brainEl.setAttribute("fill", "#d95b75");
            stagEl.setAttribute("stroke", "#ffb8c6");
            coralEl.style.opacity = "1";
          }

          const algaeScale = 1 + Math.min(0.65, bleachingPct / 140);
          algaeTuft.setAttribute("transform", `scale(${algaeScale})`);
          algaeTuft.setAttribute("fill", bleachingPct >= 45 ? "#2ec4b6" : "#3fa69b");

          let aliveCount = 0;
          const totalCount = BENTHIC.length + SPECIES.length;

          [...BENTHIC, ...SPECIES].forEach(n => {
            const alive = isNodeAlive(n);
            if (alive) aliveCount++;
            const el = document.getElementById(`node-${n.id}`);
            if (!el) return;

            let opacity = alive ? 1.0 : 0.22;
            let filter = alive ? "none" : "grayscale(95%)";

            if (hoveredNode && hoveredNode !== n.id) {
              const connected = LINKS.some(l =>
                (l.source === hoveredNode && l.target === n.id) ||
                (l.target === hoveredNode && l.source === n.id)
              );
              opacity = connected ? (alive ? 1.0 : 0.35) : 0.14;
            }
            el.style.opacity = opacity;
            el.style.filter = filter;
          });

          let intactLinks = 0;
          LINKS.forEach(lk => {
            const line = document.getElementById(`link-${lk.id}`);
            const sAlive = isNodeAlive(nodeMap[lk.source]);
            const tAlive = isNodeAlive(nodeMap[lk.target]);
            const linkAlive = sAlive && tAlive;
            if (linkAlive) intactLinks++;

            const isHovered = hoveredNode && (lk.source === hoveredNode || lk.target === hoveredNode);

            if (!linkAlive) {
              line.setAttribute("stroke", "#64748b");
              line.setAttribute("stroke-opacity", "0.08");
              line.setAttribute("stroke-width", "0.8");
            } else if (isHovered) {
              line.setAttribute("stroke", lk.isDirectBenthic ? "#ffb8c6" : "#e5be78");
              line.setAttribute("stroke-opacity", "0.95");
              line.setAttribute("stroke-width", "2.4");
            } else {
              line.setAttribute("stroke", lk.isDirectBenthic ? "#ffb8c6" : "#a8cde0");
              line.setAttribute("stroke-opacity", hoveredNode ? "0.08" : (lk.isDirectBenthic ? "0.30" : "0.20"));
              line.setAttribute("stroke-width", "1.2");
            }
          });

          const guildPct = Math.round((aliveCount / totalCount) * 100);
          const linkPct = Math.round((intactLinks / LINKS.length) * 100);

          document.getElementById("kpi-guilds").textContent = `${aliveCount} / ${totalCount} (${guildPct}%)`;
          document.getElementById("kpi-links").textContent = `${linkPct}%`;
          document.getElementById("hud-status-sub").textContent = `${aliveCount} of ${totalCount} representative guilds active`;

          const statusTitle = document.getElementById("hud-status-title");
          const narrative = document.getElementById("narrative-text");

          if (bleachingPct === 0 && disabledNodes.size === 0) {
            statusTitle.textContent = "Living Reef: 100% Connected";
            statusTitle.style.color = "#3fa69b";
            narrative.textContent = `0% Bleached (0.0 DHW): Healthy reef — calcifying corals and seagrasses anchor all 37 guilds.`;
          } else if (bleachingPct < 30) {
            statusTitle.textContent = `Early Thermal Stress: ${linkPct}% Connected`;
            statusTitle.style.color = "#e5be78";
            narrative.textContent = `${bleachingPct}% Bleached (~${dhw} DHW): Rising heat stresses symbiotic zooxanthellae; sensitive corals begin paling.`;
          } else if (bleachingPct < 60) {
            statusTitle.textContent = `Algal Phase Shift: ${linkPct}% Connected`;
            statusTitle.style.color = "#ffb8c6";
            narrative.textContent = `${bleachingPct}% Bleached (~${dhw} DHW): Stony corals bleach white; turf algae overgrows dead skeleton while corallivores decline.`;
          } else if (bleachingPct < 85) {
            statusTitle.textContent = `Severe Trophic Cascade: ${linkPct}% Connected`;
            statusTitle.style.color = "#d95b75";
            narrative.textContent = `${bleachingPct}% Bleached (~${dhw} DHW): Structural reef collapse severs benthic prey links, starving mid-trophic & apex predators.`;
          } else {
            statusTitle.textContent = `Reef Ecosystem Collapse: ${linkPct}% Connected`;
            statusTitle.style.color = "#f87171";
            narrative.textContent = `${bleachingPct}% Bleached (~${dhw} DHW): Algae-dominated rubble remains; complex Caribbean reef food web has collapsed.`;
          }

          document.querySelectorAll(".preset-btn").forEach(btn => {
            btn.classList.toggle("active", Number(btn.dataset.val) === Number(bleachingPct));
          });
        }

        function onSliderInput(val) {
          bleachingPct = Number(val);
          updateVisuals();
        }

        function setBleaching(val) {
          bleachingPct = Number(val);
          document.getElementById("bleach-slider").value = bleachingPct;
          updateVisuals();
        }

        function toggleAutoPlay() {
          const btn = document.getElementById("play-btn");
          if (autoTimer) {
            clearInterval(autoTimer);
            autoTimer = null;
            btn.textContent = "Play Auto-Cycle";
          } else {
            btn.textContent = "Pause Auto-Cycle";
            autoTimer = setInterval(() => {
              bleachingPct = bleachingPct >= 100 ? 0 : bleachingPct + 5;
              document.getElementById("bleach-slider").value = bleachingPct;
              updateVisuals();
            }, 650);
          }
        }

        function toggleLegend() {
          const details = document.getElementById("legend-details");
          const src = document.getElementById("legend-source");
          const btn = document.getElementById("toggle-legend-btn");
          const hidden = details.style.display === "none";
          details.style.display = hidden ? "inline-flex" : "none";
          src.style.display = hidden ? "block" : "none";
          btn.textContent = hidden ? "Hide" : "Show";
        }

        initScene();
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=715, scrolling=False)


def simulate_reef(temp_c, ph_val, enso_freq, lanina_freq, turbidity, do_val, years=10):
    coral_cover = 65.0
    records = []
    for yr in range(1, years + 1):
        is_el_nino = yr % enso_freq == 0
        is_la_nina = (yr % lanina_freq == 0) and not is_el_nino
        effective_temp = temp_c + (1.35 if is_el_nino else (-0.85 if is_la_nina else 0.0))
        dhw = max(0.0, effective_temp - 28.2) * 4.6
        ph_stress = max(0.0, (8.05 - ph_val) * 65.0)
        turb_stress = max(0.0, (turbidity - 2.5) * 3.8)
        o2_stress = max(0.0, (6.0 - do_val) * 8.5)
        bleach_pct = min(100.0, max(0.0, (dhw * 8.2) + (ph_stress * 0.42) + (turb_stress * 0.35) + o2_stress))

        if bleach_pct >= 30.0:
            coral_cover = max(2.0, coral_cover - (bleach_pct - 22.0) * 0.48)
        else:
            boost = 1.6 if is_la_nina else 1.0
            if ph_val >= 8.05 and turbidity <= 2.5 and bleach_pct < 12.0:
                coral_cover = min(90.0, coral_cover + 4.2 * boost)
            elif bleach_pct < 22.0:
                coral_cover = min(90.0, coral_cover + 1.8 * boost)

        fish_idx = min(
            100.0,
            max(5.0, (coral_cover * 0.95) + (do_val * 4.2) - (turb_stress * 2.2) - (bleach_pct * 0.15)),
        )
        event_label = (
            "El Niño Heatwave"
            if is_el_nino
            else ("La Niña Cooling" if is_la_nina else "Baseline Ocean")
        )
        records.append(
            {
                "year": yr,
                "temp": round(effective_temp, 1),
                "bleaching": round(bleach_pct, 1),
                "cover": round(coral_cover, 1),
                "fish": round(fish_idx, 0),
                "event": event_label,
            }
        )
    return records


def render_reef_tank(
    height_px: int,
    tank_height_px: int,
    init_title: str,
    init_sub: str,
    init_status: str,
    init_gauge_pct: float,
    play_label: str,
    slider_max: int,
    slider_step: int,
    slider_val: int,
    disp_text: str,
    quick_label: str,
    quick_buttons: list[tuple[str, str]],
    kpi_cards: list[tuple[str, str, str]],
    custom_js_logic: str,
):
    quick_html = (
        f'<div class="quick-row"><span class="quick-label">{quick_label}</span>'
        + "".join(f'<button class="quick-btn" onclick="{fn}">{lbl}</button>' for lbl, fn in quick_buttons)
        + "</div>"
        if quick_buttons
        else ""
    )

    kpi_html = (
        '<div class="live-kpi-grid">'
        + "".join(
            f'<div class="live-kpi"><div class="live-kpi-lbl">{lbl}</div><div id="{kid}" class="live-kpi-val">{val}</div></div>'
            for kid, lbl, val in kpi_cards
        )
        + "</div>"
        if kpi_cards
        else ""
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
  @import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&display=swap");
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: transparent; font-family: "Plus Jakarta Sans", sans-serif; color: #fdf6f0; overflow: hidden; }}
  .ocean-wrapper {{ width: 100%; border-radius: 10px; overflow: hidden; border: 1px solid #2a69b0; background: #10488c; }}
  .ocean-card {{ width: 100%; height: {tank_height_px}px; position: relative; overflow: hidden; background: #0c3c78; }}
  svg {{ display: block; width: 100%; height: 100%; }}
  @keyframes swayTentacles {{ 0%, 100% {{ transform: rotate(0deg); }} 50% {{ transform: rotate(3.2deg); }} }}
  @keyframes riseBubble {{ 0% {{ transform: translate3d(0, 0, 0); opacity: 0; }} 20% {{ opacity: 0.65; }} 85% {{ opacity: 0.55; }} 100% {{ transform: translate3d(12px, -420px, 0); opacity: 0; }} }}
  @keyframes swimClownfish {{ 0% {{ transform: translate3d(-90px, 0, 0); }} 50% {{ transform: translate3d(520px, -12px, 0); }} 100% {{ transform: translate3d(1100px, 6px, 0); }} }}
  @keyframes swimBlueTang {{ 0% {{ transform: translate3d(1100px, 0, 0) scaleX(-1); }} 50% {{ transform: translate3d(550px, 12px, 0) scaleX(-1); }} 100% {{ transform: translate3d(-90px, -6px, 0) scaleX(-1); }} }}
  @keyframes swimYellowFish {{ 0% {{ transform: translate3d(-60px, 0, 0); }} 50% {{ transform: translate3d(480px, 9px, 0); }} 100% {{ transform: translate3d(1080px, -4px, 0); }} }}
  .anemone-1 {{ transform-origin: 640px 430px; animation: swayTentacles 4.5s ease-in-out infinite; }}
  .b1 {{ animation: riseBubble 5s ease-in infinite; }}
  .b2 {{ animation: riseBubble 6s ease-in infinite 1.5s; }}
  .b3 {{ animation: riseBubble 4.6s ease-in infinite 2.7s; }}
  .fish-1 {{ animation: swimClownfish 19s linear infinite; }}
  .fish-2 {{ animation: swimBlueTang 23s linear infinite 4s; }}
  .fish-3 {{ animation: swimYellowFish 17s linear infinite 8s; }}
  .coral-part {{ transition: fill 0.9s ease, stroke 0.9s ease; }}
  .hud {{ position: absolute; top: 14px; left: 16px; background: rgba(9, 44, 89, 0.92); border: 1px solid #2a69b0; border-radius: 10px; padding: 10px 15px; min-width: 320px; }}
  .hud-title {{ font-size: 1.02rem; font-weight: 800; color: #fdf6f0; }}
  .hud-sub {{ font-size: 0.84rem; font-weight: 500; color: #b8d4f0; margin-top: 2px; }}
  .hud-gauge-bar {{ width: 100%; height: 7px; background: rgba(255, 255, 255, 0.16); border-radius: 4px; margin-top: 7px; overflow: hidden; }}
  .hud-gauge-fill {{ height: 100%; background: #3fa69b; border-radius: 4px; transition: width 0.6s ease, background 0.6s ease; }}
  .hud-status {{ font-size: 0.78rem; font-weight: 600; color: #8be0d6; margin-top: 4px; display: inline-block; }}
  .controls-bar {{ background: #10488c; padding: 11px 16px; border-top: 1px solid #2a69b0; display: flex; flex-direction: column; gap: 8px; }}
  .slider-row {{ display: flex; align-items: center; gap: 12px; }}
  .play-btn {{ background: #ffb8c6; color: #092c59; font-family: "Plus Jakarta Sans", sans-serif; font-weight: 800; font-size: 0.84rem; padding: 6px 14px; border-radius: 8px; border: none; cursor: pointer; flex-shrink: 0; min-width: 155px; }}
  .play-btn:hover {{ background: #ffcdd7; }}
  .timeline-slider {{ flex-grow: 1; -webkit-appearance: none; height: 8px; border-radius: 4px; background: #092c59; outline: none; cursor: pointer; }}
  .timeline-slider::-webkit-slider-thumb {{ -webkit-appearance: none; width: 18px; height: 18px; border-radius: 50%; background: #ffb8c6; border: 2px solid #fdf6f0; cursor: pointer; }}
  .year-display {{ font-weight: 800; font-size: 1.08rem; color: #e5be78; min-width: 64px; text-align: right; }}
  .quick-row {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .quick-label {{ font-size: 0.78rem; font-weight: 700; color: #b8d4f0; margin-right: 4px; }}
  .quick-btn {{ background: #092c59; border: 1px solid #2a69b0; color: #fdf6f0; font-family: "Plus Jakarta Sans", sans-serif; font-size: 0.78rem; font-weight: 600; padding: 4px 10px; border-radius: 6px; cursor: pointer; }}
  .quick-btn:hover {{ background: #1659a8; border-color: #ffb8c6; }}
  .live-kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .live-kpi {{ background: #092c59; border: 1px solid #2a69b0; border-radius: 8px; padding: 7px 10px; }}
  .live-kpi-lbl {{ font-size: 0.68rem; text-transform: uppercase; color: #b8d4f0; font-weight: 700; }}
  .live-kpi-val {{ font-weight: 800; font-size: 1.02rem; color: #fdf6f0; margin-top: 1px; }}
</style></head>
<body>
<div class="ocean-wrapper">
  <div class="ocean-card">
    <svg viewBox="0 0 1000 450" preserveAspectRatio="none">
      <rect width="1000" height="450" fill="#14529e" />
      <rect y="150" width="1000" height="160" fill="#0c3c78" />
      <rect y="310" width="1000" height="140" fill="#092c59" />
      <path d="M 0 372 Q 250 326 500 356 T 1000 346 L 1000 450 L 0 450 Z" fill="#072245" />
      <path d="M 0 392 Q 230 364 470 388 T 1000 378 L 1000 450 L 0 450 Z" fill="#cbb682" />
      <ellipse cx="300" cy="412" rx="45" ry="13" fill="#b5a06d" /><ellipse cx="580" cy="420" rx="70" ry="16" fill="#b5a06d" /><ellipse cx="850" cy="414" rx="60" ry="14" fill="#b5a06d" />
      <g id="staghorn">
        <path id="c-staghorn" class="coral-part" d="M 130 412 Q 135 332 120 272 Q 115 222 95 172 Q 90 152 85 142 Q 96 147 106 167 Q 128 217 135 267 Q 150 217 168 162 Q 178 122 185 102 Q 195 107 195 130 Q 190 167 174 227 Q 196 207 224 177 Q 244 157 255 147 Q 257 157 250 172 Q 228 212 196 257 Q 185 327 180 412 Z" fill="#d95b75" />
        <path id="c-staghorn-b1" class="coral-part" d="M 138 282 Q 85 247 65 212 Q 60 202 70 204 Q 85 220 132 252 Z" fill="#d95b75" />
        <path id="c-staghorn-b2" class="coral-part" d="M 174 262 Q 222 237 250 217 Q 257 212 255 220 Q 238 242 180 282 Z" fill="#d95b75" />
        <circle id="c-stip-1" class="coral-part" cx="85" cy="142" r="5" fill="#ffb8c6" /><circle id="c-stip-2" class="coral-part" cx="185" cy="102" r="5.5" fill="#ffb8c6" /><circle id="c-stip-3" class="coral-part" cx="255" cy="147" r="5" fill="#ffb8c6" /><circle id="c-stip-4" class="coral-part" cx="65" cy="207" r="4.5" fill="#ffb8c6" />
      </g>
      <g id="brain">
        <path id="c-brain" class="coral-part" d="M 280 412 C 275 352, 305 292, 365 292 C 425 292, 455 352, 450 412 Z" fill="#e5be78" />
        <path id="c-bridge-1" class="coral-part" d="M 320 397 Q 308 357 336 340 Q 364 324 352 364 Q 346 386 362 397" stroke="#9c7838" stroke-width="5" fill="none" stroke-linecap="round" />
        <path id="c-bridge-2" class="coral-part" d="M 364 397 Q 376 352 392 330 Q 414 314 404 354 Q 398 382 420 397" stroke="#9c7838" stroke-width="5" fill="none" stroke-linecap="round" />
        <path id="c-bridge-3" class="coral-part" d="M 336 324 Q 365 304 392 317" stroke="#9c7838" stroke-width="4.5" fill="none" stroke-linecap="round" />
        <path id="c-bridge-4" class="coral-part" d="M 296 392 Q 290 370 308 352" stroke="#9c7838" stroke-width="4.5" fill="none" stroke-linecap="round" />
      </g>
      <g id="tubes">
        <path id="c-tube-1" class="coral-part" d="M 470 422 L 476 347 Q 487 341 498 347 L 504 422 Z" fill="#ffb8c6" />
        <ellipse id="c-ttip-1" class="coral-part" cx="487" cy="347" rx="11" ry="4.5" fill="#e5be78" /><ellipse cx="487" cy="347" rx="6.5" ry="2.8" fill="#092c59" />
        <path id="c-tube-2" class="coral-part" d="M 498 422 L 506 362 Q 517 357 528 362 L 535 422 Z" fill="#ffb8c6" />
        <ellipse id="c-ttip-2" class="coral-part" cx="517" cy="362" rx="10" ry="4" fill="#e5be78" /><ellipse cx="517" cy="362" rx="6" ry="2.2" fill="#092c59" />
      </g>
      <g class="anemone-1">
        <path id="c-ane-1" class="coral-part" d="M 610 422 Q 598 362 580 307 Q 568 268 562 242 Q 571 248 580 274 Q 604 330 622 422 Z" fill="#3fa69b" />
        <path id="c-ane-2" class="coral-part" d="M 622 422 Q 628 352 634 284 Q 640 234 646 202 Q 653 212 652 244 Q 646 317 640 422 Z" fill="#3fa69b" />
        <path id="c-ane-3" class="coral-part" d="M 634 422 Q 656 357 678 302 Q 700 252 716 224 Q 719 238 700 274 Q 672 340 650 422 Z" fill="#3fa69b" />
        <path id="c-ane-4" class="coral-part" d="M 616 422 Q 588 372 554 328 Q 538 306 526 294 Q 540 300 560 322 Q 594 367 628 422 Z" fill="#3fa69b" />
        <circle id="c-ane-tip-1" class="coral-part" cx="562" cy="242" r="5.5" fill="#99f6e4" /><circle id="c-ane-tip-2" class="coral-part" cx="646" cy="202" r="6" fill="#99f6e4" /><circle id="c-ane-tip-3" class="coral-part" cx="716" cy="224" r="5.5" fill="#99f6e4" /><circle id="c-ane-tip-4" class="coral-part" cx="526" cy="294" r="5" fill="#99f6e4" />
      </g>
      <g id="plate">
        <ellipse id="c-plate-1" class="coral-part" cx="850" cy="397" rx="95" ry="20" fill="#74c2e1" /><ellipse id="c-plate-rim-1" class="coral-part" cx="850" cy="393" rx="88" ry="15" fill="#b8d4f0" />
        <path d="M 830 397 L 845 342 L 868 342 L 858 397 Z" fill="#1e5fa8" />
        <ellipse id="c-plate-2" class="coral-part" cx="840" cy="342" rx="80" ry="18" fill="#74c2e1" /><ellipse id="c-plate-rim-2" class="coral-part" cx="840" cy="338" rx="72" ry="13" fill="#b8d4f0" />
        <path d="M 840 342 L 856 287 L 874 287 L 858 342 Z" fill="#1e5fa8" />
        <ellipse id="c-plate-3" class="coral-part" cx="862" cy="287" rx="62" ry="15" fill="#74c2e1" /><ellipse id="c-plate-rim-3" class="coral-part" cx="862" cy="283" rx="54" ry="11" fill="#b8d4f0" />
      </g>
      <g id="fish-group" opacity="1.0" style="transition: opacity 0.9s ease;">
        <g class="fish-1"><g transform="translate(0, 145)"><ellipse cx="32" cy="0" rx="28" ry="16" fill="#ffb8c6" /><path d="M 23 -15 C 21 -4 21 4 23 15 L 28 14 C 26 3 26 -3 28 -14 Z" fill="#fdf6f0" /><path d="M 38 -13 C 36 -3 36 3 38 13 L 42 11 C 40 2 40 -2 42 -11 Z" fill="#fdf6f0" /><polygon points="6,0 -10,-12 -8,0 -10,12" fill="#d95b75" /><circle cx="49" cy="-4" r="3" fill="#fdf6f0" /><circle cx="50" cy="-4" r="1.5" fill="#092c59" /></g></g>
        <g class="fish-2"><g transform="translate(0, 205)"><ellipse cx="34" cy="0" rx="30" ry="18" fill="#74c2e1" /><polygon points="6,0 -12,-14 -9,0 -12,14" fill="#e5be78" /><path d="M 22 -7 Q 33 -16 44 -9 Z" fill="#e5be78" /><circle cx="51" cy="-4" r="3" fill="#fdf6f0" /><circle cx="52" cy="-4" r="1.5" fill="#092c59" /></g></g>
        <g class="fish-3"><g transform="translate(0, 82)"><polygon points="12,0 36,-22 48,0 36,22" fill="#e5be78" /><polygon points="12,0 -4,-10 -2,0 -4,10" fill="#ffb8c6" /><line x1="42" y1="-18" x2="42" y2="18" stroke="#092c59" stroke-width="3" /><circle cx="45" cy="-4" r="2.6" fill="#fdf6f0" /><circle cx="46" cy="-4" r="1.3" fill="#092c59" /></g></g>
      </g>
      <g fill="#b8d4f0" opacity="0.75">
        <circle cx="170" cy="395" r="4" class="b1" /><circle cx="360" cy="375" r="5" class="b2" /><circle cx="500" cy="390" r="3.8" class="b3" /><circle cx="660" cy="398" r="4.5" class="b1" /><circle cx="860" cy="370" r="4" class="b2" />
      </g>
    </svg>
    <div class="hud">
      <div id="hud-title" class="hud-title">{init_title}</div>
      <div id="hud-sub" class="hud-sub">{init_sub}</div>
      <div class="hud-gauge-bar"><div id="hud-gauge-fill" class="hud-gauge-fill" style="width:{init_gauge_pct}%;"></div></div>
      <div id="hud-status" class="hud-status">{init_status}</div>
    </div>
  </div>
  <div class="controls-bar">
    <div class="slider-row">
      <button id="btn-play" class="play-btn" onclick="togglePlay()">{play_label}</button>
      <input id="tank-slider" type="range" class="timeline-slider" min="0" max="{slider_max}" step="{slider_step}" value="{slider_val}" oninput="onSliderDrag(this.value)">
      <div id="tank-disp" class="year-display">{disp_text}</div>
    </div>
    {quick_html}
    {kpi_html}
  </div>
</div>
<script>
  function hexToRgb(hex) {{ const h = hex.replace("#", ""); return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)]; }}
  function rgbToHex(r, g, b) {{ const f = c => Math.round(c).toString(16).padStart(2, "0"); return "#" + f(r) + f(g) + f(b); }}
  function interpColor(v, hH, hB, hD) {{
    const val = Math.max(0, Math.min(100, v)), rH = hexToRgb(hH), rB = hexToRgb(hB), rD = hexToRgb(hD);
    const [a, b, t] = val <= 50 ? [rH, rB, val / 50] : [rB, rD, (val - 50) / 50];
    return rgbToHex(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t);
  }}
  function paintReefColors(v) {{
    const setFill = (ids, col) => ids.forEach(id => document.getElementById(id).setAttribute("fill", col));
    setFill(["c-staghorn", "c-staghorn-b1", "c-staghorn-b2"], interpColor(v, "#d95b75", "#fdf6f0", "#52525b"));
    setFill(["c-stip-1", "c-stip-2", "c-stip-3", "c-stip-4", "c-ttip-1", "c-ttip-2"], interpColor(v, "#ffb8c6", "#ffffff", "#3f3f46"));
    setFill(["c-brain"], interpColor(v, "#e5be78", "#fdf6f0", "#52525b"));
    ["c-bridge-1", "c-bridge-2", "c-bridge-3", "c-bridge-4"].forEach(id => document.getElementById(id).setAttribute("stroke", interpColor(v, "#9c7838", "#cbd5e1", "#3f3f46")));
    setFill(["c-tube-1", "c-tube-2"], interpColor(v, "#ffb8c6", "#fdf6f0", "#52525b"));
    setFill(["c-ane-1", "c-ane-2", "c-ane-3", "c-ane-4"], interpColor(v, "#3fa69b", "#fdf6f0", "#52525b"));
    setFill(["c-ane-tip-1", "c-ane-tip-2", "c-ane-tip-3", "c-ane-tip-4"], interpColor(v, "#99f6e4", "#ffffff", "#27272a"));
    setFill(["c-plate-1", "c-plate-2", "c-plate-3"], interpColor(v, "#74c2e1", "#fdf6f0", "#52525b"));
    setFill(["c-plate-rim-1", "c-plate-rim-2", "c-plate-rim-3"], interpColor(v, "#b8d4f0", "#e2e8f0", "#3f3f46"));
    document.getElementById("fish-group").style.opacity = Math.max(0.14, 1 - (v / 85));
  }}
  {custom_js_logic}
</script>
</body></html>"""
    components.html(html, height=height_px)


# ------------------------------------------------------------------------------
# 7 VISUALIZATIONS ALIGNED WITH GROUP OUTLINE + INTERACTIVE ANIMATION PAGE
# ------------------------------------------------------------------------------

# VIS 1 (Malvi): Where warm-water coral reefs grow (4 Key Reef Systems)
def render_vis_01_malvi(df_global: pd.DataFrame | None):
    chapter_heading(
        "Visualization 1 — Where Warm-Water Coral Reefs Grow",
        "Where Warm-Water Coral Reefs Grow: 4 Key Reef Systems",
    )
    if df_global is None:
        st.warning("Dataset global_bleaching_environmental.csv not found.")
        return

    SLIDE_REGIONS = {
        "Overall Key Reef Systems": {
            "num": "All",
            "title": "Warm-Water Coral Reefs",
            "desc": "Warm water supports reef growth. Clear, shallow water lets sunlight reach the algae that feed many corals. Bleaching focus: Excess heat can make warm-water corals lose the algae that nourish them.",
            "rot": dict(lon=115, lat=0),
        },
        "1. Mesoamerican Reef": {
            "num": "1",
            "title": "1. Mesoamerican Reef",
            "desc": "Runs along four Caribbean coasts, from Mexico to Honduras.",
            "rot": dict(lon=-86, lat=18),
        },
        "2. Red Sea reefs": {
            "num": "2",
            "title": "2. Red Sea reefs",
            "desc": "Some northern reefs have shown unusually high heat tolerance.",
            "rot": dict(lon=38, lat=21),
        },
        "3. Coral Triangle": {
            "num": "3",
            "title": "3. Coral Triangle",
            "desc": "Home to about three-quarters of the world's reef-building coral species.",
            "rot": dict(lon=126, lat=-2),
        },
        "4. Great Barrier Reef": {
            "num": "4",
            "title": "4. Great Barrier Reef",
            "desc": "The world's largest reef system spans 2,300 km off northeast Australia.",
            "rot": dict(lon=147, lat=-18),
        },
    }

    selected_focus = st.selectbox(
        "Focus on key reef region:",
        list(SLIDE_REGIONS.keys()),
        index=0,
        key="v1_slide_region",
    )
    active_meta = SLIDE_REGIONS[selected_focus]

    def classify_slide_region(row):
        lat, lon = row["Latitude_Degrees"], row["Longitude_Degrees"]
        country = str(row.get("Country_Name", ""))
        eco = str(row.get("Ecoregion_Name", ""))

        if (15.0 <= lat <= 22.5 and -90.0 <= lon <= -82.0) or country in ["Belize", "Honduras", "Guatemala"]:
            return "1. Mesoamerican Reef"
        if (12.0 <= lat <= 30.0 and 32.0 <= lon <= 44.0) or "Red Sea" in eco:
            return "2. Red Sea reefs"
        if (-25.0 <= lat <= -10.0 and 142.0 <= lon <= 154.0) or "Great Barrier" in eco:
            return "4. Great Barrier Reef"
        if (-11.0 <= lat <= 15.0 and 115.0 <= lon <= 162.0) or country in [
            "Indonesia", "Philippines", "Malaysia", "Papua New Guinea", "Solomon Islands", "Timor-Leste"
        ]:
            return "3. Coral Triangle"
        return "Other Tropical Reefs"

    valid_geo = df_global.dropna(subset=["Latitude_Degrees", "Longitude_Degrees", "Percent_Bleaching"]).copy()
    valid_geo["Ecoregion_Name"] = valid_geo["Ecoregion_Name"].fillna("Unassigned Ecoregion").astype(str)
    valid_geo["Slide_Region"] = valid_geo.apply(classify_slide_region, axis=1)

    bg_points = (
        valid_geo.groupby(["Ecoregion_Name", "Slide_Region"], as_index=False)
        .agg(
            lat=("Latitude_Degrees", "mean"),
            lon=("Longitude_Degrees", "mean"),
            mean_bleach=("Percent_Bleaching", "mean"),
            surveys=("Percent_Bleaching", "size"),
        )
        .query("surveys >= 5")
    )

    callout_pins = pd.DataFrame([
        {"Region": "1. Mesoamerican Reef", "Pin": "1", "lat": 18.5, "lon": -87.0, "Note": SLIDE_REGIONS["1. Mesoamerican Reef"]["desc"]},
        {"Region": "2. Red Sea reefs", "Pin": "2", "lat": 22.0, "lon": 38.0, "Note": SLIDE_REGIONS["2. Red Sea reefs"]["desc"]},
        {"Region": "3. Coral Triangle", "Pin": "3", "lat": -1.5, "lon": 126.0, "Note": SLIDE_REGIONS["3. Coral Triangle"]["desc"]},
        {"Region": "4. Great Barrier Reef", "Pin": "4", "lat": -18.2, "lon": 147.7, "Note": SLIDE_REGIONS["4. Great Barrier Reef"]["desc"]},
    ])

    st.markdown(
        f"""
        <div style="background:#10488c; border:1px solid #2a69b0; border-left:5px solid #ffb8c6;
                    border-radius:10px; padding:10px 16px; margin-bottom:12px;">
            <div style="font-weight:800; color:#ffb8c6; font-size:0.95rem;">{active_meta['title']}</div>
            <div style="color:#fdf6f0; font-size:0.86rem; margin-top:2px;">{active_meta['desc']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1a, col1b = st.columns([1.55, 1])
    with col1a:
        fig_globe = go.Figure()

        lons_line = list(range(-180, 181, 10))
        for lat_val, lbl, dash_style in [
            (23.44, "Tropic of Cancer (23.5°N)", "dash"),
            (0.0, "Equator (0°)", "dot"),
            (-23.44, "Tropic of Capricorn (23.5°S)", "dash"),
        ]:
            fig_globe.add_trace(
                go.Scattergeo(
                    lat=[lat_val] * len(lons_line),
                    lon=lons_line,
                    mode="lines",
                    line=dict(color="rgba(116, 194, 225, 0.45)", width=1.1, dash=dash_style),
                    name=lbl,
                    hoverinfo="name",
                    showlegend=False,
                )
            )

        fig_globe.add_trace(
            go.Scattergeo(
                lat=bg_points["lat"],
                lon=bg_points["lon"],
                mode="markers",
                name="Mapped warm-water reef extent",
                marker=dict(
                    size=np.clip(np.sqrt(bg_points["surveys"]) * 0.75, 5, 22),
                    color=bg_points["mean_bleach"],
                    colorscale=[
                        [0.0, PALETTE["turtle_teal"]],
                        [0.45, PALETTE["sand_gold"]],
                        [0.75, PALETTE["coral_pink"]],
                        [1.0, PALETTE["coral_rose"]],
                    ],
                    cmin=0,
                    cmax=50,
                    colorbar=dict(title="Bleach %", thickness=12, len=0.68),
                    line=dict(color="rgba(253, 246, 240, 0.75)", width=0.8),
                    opacity=0.88,
                ),
                text=bg_points["Ecoregion_Name"],
                customdata=np.stack([bg_points["Slide_Region"], bg_points["surveys"], bg_points["mean_bleach"]], axis=-1),
                hovertemplate=(
                    "<b>%{text}</b><br>Slide Region: %{customdata[0]}<br>"
                    "Surveys: %{customdata[1]:,}<br>Mean Bleaching: %{customdata[2]:.1f}%<extra></extra>"
                ),
            )
        )

        pin_sizes = [
            24 if (selected_focus == "Overall Key Reef Systems" or r["Region"] == selected_focus) else 16
            for _, r in callout_pins.iterrows()
        ]
        fig_globe.add_trace(
            go.Scattergeo(
                lat=callout_pins["lat"],
                lon=callout_pins["lon"],
                mode="markers+text",
                text=callout_pins["Pin"],
                textposition="middle center",
                textfont=dict(color="#092c59", size=12, family="Plus Jakarta Sans, sans-serif"),
                marker=dict(
                    size=pin_sizes,
                    color=PALETTE["coral_pink"],
                    line=dict(color="#fdf6f0", width=2),
                ),
                customdata=np.stack([callout_pins["Region"], callout_pins["Note"]], axis=-1),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
                showlegend=False,
            )
        )

        fig_globe.update_geos(
            projection_type="orthographic",
            projection_rotation=active_meta["rot"],
            showocean=True,
            oceancolor="#092c59",
            showland=True,
            landcolor="#155299",
            showcountries=True,
            countrycolor="rgba(184, 212, 240, 0.30)",
            coastlinecolor="#74c2e1",
            coastlinewidth=0.9,
            lataxis=dict(showgrid=True, gridcolor="rgba(184, 212, 240, 0.14)"),
            lonaxis=dict(showgrid=True, gridcolor="rgba(184, 212, 240, 0.14)"),
            showframe=True,
            framecolor="#2a69b0",
            framewidth=1.4,
            bgcolor="rgba(0, 0, 0, 0)",
        )
        fig_globe.update_layout(
            **make_layout(
                height=510,
                margin=dict(l=15, r=15, t=52, b=18),
                title=dict(text="Mapped Warm-Water Reef Extent & 4 Key Systems", y=0.96, font=dict(size=14)),
                showlegend=False,
            )
        )
        st.plotly_chart(fig_globe, use_container_width=True, config={"displayModeBar": False})

    with col1b:
        slide_order = [
            "4. Great Barrier Reef",
            "3. Coral Triangle",
            "2. Red Sea reefs",
            "1. Mesoamerican Reef",
        ]
        reg_summary = (
            valid_geo[valid_geo["Slide_Region"].isin(slide_order)]
            .groupby("Slide_Region", as_index=False)
            .agg(
                surveys=("Percent_Bleaching", "size"),
                mean_bleach=("Percent_Bleaching", "mean"),
            )
        )
        reg_summary["Slide_Region"] = pd.Categorical(reg_summary["Slide_Region"], categories=slide_order, ordered=True)
        reg_summary = reg_summary.sort_values("Slide_Region", ascending=True)

        bar_colors = [
            PALETTE["sand_gold"] if r == selected_focus else PALETTE["coral_pink"]
            for r in reg_summary["Slide_Region"]
        ]
        max_x = float(reg_summary["surveys"].max()) * 1.65 if len(reg_summary) else 100.0

        fig_bar = go.Figure(
            go.Bar(
                x=reg_summary["surveys"],
                y=reg_summary["Slide_Region"],
                orientation="h",
                marker=dict(color=bar_colors, line=dict(color=PALETTE["coral_rose"], width=1.2)),
                text=reg_summary.apply(lambda r: f" {r['surveys']:,} ({r['mean_bleach']:.1f}%)", axis=1),
                textposition="outside",
                textfont=dict(size=12, color="#fdf6f0"),
                constraintext="none",
                cliponaxis=False,
                customdata=reg_summary["mean_bleach"],
                hovertemplate="<b>%{y}</b><br>Surveys: %{x:,}<br>Mean Bleaching: %{customdata:.1f}%<extra></extra>",
            )
        )
        fig_bar.update_layout(
            **make_layout(
                height=510,
                margin=dict(l=12, r=30, t=68, b=48),
                title=dict(
                    text="Surveys & Bleaching % by Region",
                    x=0.0,
                    xanchor="left",
                    y=0.95,
                    font=dict(size=13.5),
                ),
                xaxis=dict(title="Empirical Reef Surveys (Count)", range=[0, max_x], **AXIS_STYLE),
                yaxis=dict(title="", automargin=True, **AXIS_STYLE),
            )
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    tropical_share = valid_geo["Latitude_Degrees"].between(-23.44, 23.44).mean() * 100.0
    total_key_surveys = int(reg_summary["surveys"].sum())

    takeaway_dropdown(
        f"In the empirical dataset, **{tropical_share:.1f}%** of monitored warm-water coral reef surveys sit inside the tropical belt between the **Tropic of Cancer (23.5°N)** and **Tropic of Capricorn (23.5°S)**. Across the four flagship systems (**{total_key_surveys:,}** combined surveys)—**(1) Mesoamerican Reef**, **(2) Red Sea reefs**, **(3) Coral Triangle**, and **(4) Great Barrier Reef**—excess ocean heat disrupts the symbiotic algae that nourish corals, driving measurable bleaching across every province."
    )


# VIS 2 (Ahmad): Global Warming by Years & Water Temperature (1994–2020)
def render_vis_02_ahmad(df_global: pd.DataFrame | None):
    chapter_heading(
        "Visualization 2 — Ocean Warming & Thermal Stress",
        "Global Warming by Years & Sea Surface Temperature Anomalies (1994–2020)",
    )
    if df_global is None:
        st.warning("Dataset global_bleaching_environmental.csv not found.")
        return

    warm_df = (
        df_global.dropna(subset=["Date_Year", "SSTA"])
        .query("1994 <= Date_Year <= 2020")
        .groupby("Date_Year")
        .agg(
            mean_ssta=("SSTA", "mean"),
            mean_dhw=("SSTA_DHW", "mean"),
            n=("SSTA", "size"),
        )
        .reindex(range(1994, 2021))
        .reset_index()
    )
    warm_df["ssta_rolling_5yr"] = warm_df["mean_ssta"].rolling(window=5, min_periods=3, center=True).mean()

    col2a, col2b = st.columns([1.45, 1])
    with col2a:
        fig_warm = go.Figure()
        bar_colors = [
            PALETTE["coral_rose"] if pd.notna(v) and v >= 0 else PALETTE["lagoon_blue"]
            for v in warm_df["mean_ssta"]
        ]
        fig_warm.add_trace(
            go.Bar(
                x=warm_df["Date_Year"],
                y=warm_df["mean_ssta"],
                name="Annual SSTA (°C)",
                marker_color=bar_colors,
                showlegend=False,
                hovertemplate="<b>Year %{x:.0f}</b><br>Mean SSTA: %{y:+.2f} °C<extra></extra>",
            )
        )
        fig_warm.add_trace(
            go.Bar(
                x=[None],
                y=[None],
                name="Annual SSTA (°C)",
                marker_color=PALETTE["coral_rose"],
            )
        )
        fig_warm.add_trace(
            go.Scatter(
                x=warm_df["Date_Year"],
                y=warm_df["ssta_rolling_5yr"],
                mode="lines",
                name="5-yr SSTA Trend",
                line=dict(color="#fdf6f0", width=2.4, dash="dash"),
                connectgaps=False,
                hovertemplate="<b>Year %{x:.0f}</b><br>5-yr Rolling SSTA: %{y:+.2f} °C<extra></extra>",
            )
        )
        fig_warm.add_trace(
            go.Scatter(
                x=warm_df["Date_Year"],
                y=warm_df["mean_dhw"],
                mode="lines+markers",
                name="Mean DHW (°C-wks)",
                yaxis="y2",
                line=dict(color=PALETTE["sand_gold"], width=2.5),
                marker=dict(size=6, color=PALETTE["sand_gold"]),
                connectgaps=False,
                hovertemplate="<b>Year %{x:.0f}</b><br>Mean DHW: %{y:+.2f} °C-wks<extra></extra>",
            )
        )
        fig_warm.update_layout(
            **make_layout(
                height=460,
                margin=dict(l=58, r=58, t=88, b=52),
                title=dict(
                    text="Annual Sea Surface Temperature Anomaly (SSTA) & Heat Accumulation",
                    x=0.0,
                    xanchor="left",
                    y=0.96,
                    font=dict(size=13.5),
                ),
                xaxis=dict(title="Survey Year", dtick=4, **AXIS_STYLE),
                yaxis=dict(title="Mean SSTA (°C)", zeroline=True, **AXIS_STYLE),
                yaxis2=dict(
                    title="Mean DHW (°C-weeks)",
                    overlaying="y",
                    side="right",
                    rangemode="tozero",
                    showgrid=False,
                    color=PALETTE["sand_gold"],
                    tickfont=dict(size=12, color=PALETTE["sand_gold"]),
                    title_font=dict(size=13, color=PALETTE["sand_gold"]),
                ),
                legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0.0, xanchor="left", font=dict(size=11.5)),
            )
        )
        st.plotly_chart(fig_warm, use_container_width=True, config={"displayModeBar": False})

    with col2b:
        sub_dhw = df_global.dropna(subset=["SSTA_DHW", "Percent_Bleaching"]).copy()
        tier_order = ["No Stress (0)", "Watch (0–4)", "Warning (4–8)", "Mortality (≥8)"]
        tier_colors = {
            "No Stress (0)": PALETTE["turtle_teal"],
            "Watch (0–4)": PALETTE["sand_gold"],
            "Warning (4–8)": PALETTE["coral_pink"],
            "Mortality (≥8)": PALETTE["coral_rose"],
        }
        sub_dhw["DHW_Tier"] = pd.cut(
            sub_dhw["SSTA_DHW"],
            bins=[-np.inf, 0.001, 4.0, 8.0, np.inf],
            labels=tier_order,
        )
        agg_tier = (
            sub_dhw.groupby("DHW_Tier", observed=False)
            .agg(mean_bleach=("Percent_Bleaching", "mean"))
            .reindex(tier_order)
            .reset_index()
        )
        fig_tier = go.Figure(
            go.Bar(
                x=agg_tier["DHW_Tier"].astype(str),
                y=agg_tier["mean_bleach"],
                marker_color=[tier_colors[t] for t in agg_tier["DHW_Tier"]],
                text=agg_tier["mean_bleach"].round(1).astype(str) + "%",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Mean Bleaching: %{y:.1f}%<extra></extra>",
            )
        )
        y_tier_max = max(34.0, float(agg_tier["mean_bleach"].max()) * 1.24)
        fig_tier.update_layout(
            **make_layout(
                height=460,
                margin=dict(l=52, r=25, t=88, b=52),
                title=dict(
                    text="Bleaching Response by NOAA Thermal Tier",
                    x=0.0,
                    xanchor="left",
                    y=0.96,
                    font=dict(size=13.5),
                ),
                xaxis=dict(title="NOAA DHW Thermal Stress Tier", **AXIS_STYLE),
                yaxis=dict(title="Mean Bleaching (%)", range=[0, y_tier_max], **AXIS_STYLE),
                showlegend=False,
            )
        )
        st.plotly_chart(fig_tier, use_container_width=True, config={"displayModeBar": False})

    tier_lookup = agg_tier.set_index("DHW_Tier")["mean_bleach"].to_dict()
    no_stress_b = float(tier_lookup.get("No Stress (0)", 0.0))
    mort_b = float(tier_lookup.get("Mortality (≥8)", 0.0))
    mult_str = f"{(mort_b / no_stress_b):.1f}×" if no_stress_b > 0 else "sharply"

    takeaway_dropdown(
        f"Positive ocean temperature anomalies (**SSTA > 0 °C**) have become the norm since the late 1990s. Across all valid BCO-DMO records, once accumulated heat crosses **4 °C-weeks (Warning)** and **8 °C-weeks (Mortality)**, mean bleaching surges **{mult_str}** from **{no_stress_b:.1f}%** (No Stress) to **{mort_b:.1f}%** (Mortality)."
    )


# VIS 3 (Ravi): Bleaching of Coral Reefs — Timeline (1994–2020)
def render_vis_03_ravi(df_global: pd.DataFrame | None):
    chapter_heading(
        "Visualization 3 — Historical Bleaching Timeline",
        "Historical Timeline: Coral Bleaching & Thermal Anomalies (1994–2020)",
    )
    if df_global is None:
        st.warning("Dataset global_bleaching_environmental.csv not found.")
        return

    yearly = (
        df_global.dropna(subset=["Date_Year", "Percent_Bleaching"])
        .query("1994 <= Date_Year <= 2020")
        .groupby("Date_Year")
        .agg(
            mean_bleach=("Percent_Bleaching", "mean"),
            severe_share=("Percent_Bleaching", lambda s: (s >= 30).mean() * 100),
            mean_ssta=("SSTA", "mean"),
            records=("Percent_Bleaching", "size"),
        )
        .reindex(range(1994, 2021))
        .reset_index()
    )
    # Enforce >= 15 surveys threshold for annual reliability
    sparse_mask = yearly["records"].fillna(0) < 15
    yearly.loc[sparse_mask, ["mean_bleach", "severe_share", "mean_ssta"]] = np.nan

    yearly["ENSO_State"] = yearly["mean_ssta"].apply(
        lambda v: "Warm Anomaly (SSTA ≥ +0.45°C)"
        if pd.notna(v) and v >= 0.45
        else ("Cool Anomaly (SSTA ≤ -0.35°C)" if pd.notna(v) and v <= -0.35 else "Neutral Regime")
    )
    enso_bg = {
        "Warm Anomaly (SSTA ≥ +0.45°C)": PALETTE["coral_rose"],
        "Neutral Regime": PALETTE["slate"],
        "Cool Anomaly (SSTA ≤ -0.35°C)": PALETTE["lagoon_blue"],
    }

    fig1 = go.Figure()
    for _, row in yearly.iterrows():
        fig1.add_vrect(
            x0=row["Date_Year"] - 0.5,
            x1=row["Date_Year"] + 0.5,
            fillcolor=enso_bg[row["ENSO_State"]],
            opacity=0.14,
            line_width=0,
            layer="below",
        )
    fig1.add_trace(
        go.Bar(
            x=yearly["Date_Year"],
            y=yearly["severe_share"],
            name="Severe Reefs (≥30%)",
            marker_color="rgba(217, 91, 117, 0.36)",
            hovertemplate="<b>Year %{x:.0f}</b><br>Severe Reefs (≥30%): %{y:.1f}%<extra></extra>",
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=yearly["Date_Year"],
            y=yearly["mean_bleach"],
            mode="lines+markers",
            name="Mean Bleaching (%)",
            line=dict(color=PALETTE["cream"], width=2.6),
            marker=dict(
                size=7.5,
                color=[enso_bg[e] for e in yearly["ENSO_State"]],
                line=dict(color="#092c59", width=1.1),
            ),
            connectgaps=False,
            customdata=yearly["ENSO_State"],
            hovertemplate=(
                "<b>Year %{x:.0f}</b><br>Mean Bleaching: %{y:.1f}%<br>"
                "Thermal Regime: %{customdata}<extra></extra>"
            ),
        )
    )
    fig1.add_trace(
        go.Scatter(
            x=yearly["Date_Year"],
            y=yearly["mean_ssta"],
            mode="lines",
            name="Mean SSTA (°C)",
            line=dict(color=PALETTE["sand_gold"], width=2.2, dash="dot"),
            yaxis="y2",
            connectgaps=False,
            hovertemplate="<b>Year %{x:.0f}</b><br>Mean SSTA: %{y:+.2f} °C<extra></extra>",
        )
    )
    for label, color in [
        ("Warm Anomaly (SSTA ≥ +0.45°C)", PALETTE["coral_rose"]),
        ("Neutral Regime", PALETTE["slate"]),
    ]:
        fig1.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=9, color=color, symbol="square"),
                name=label,
            )
        )

    annotation_offsets = {
        1998: (30, -24),
        2002: (0, -28),
        2005: (0, -30),
        2010: (0, -26),
        2016: (12, -30),
    }
    for _, row in yearly[yearly["Date_Year"].isin(annotation_offsets.keys())].iterrows():
        if pd.isna(row["mean_bleach"]):
            continue
        yr_int = int(row["Date_Year"])
        ax_off, ay_off = annotation_offsets[yr_int]
        fig1.add_annotation(
            x=yr_int,
            y=row["mean_bleach"],
            text=f"{yr_int} ({row['mean_bleach']:.1f}%)",
            showarrow=True,
            arrowhead=0,
            arrowcolor=PALETTE["sand_gold"],
            ax=ax_off,
            ay=ay_off,
            font=dict(color=PALETTE["cream"], size=11.5),
        )

    fig1.update_layout(
        **make_layout(
            height=495,
            margin=dict(l=60, r=62, t=82, b=62),
            xaxis=dict(title="Survey Year", dtick=4, **AXIS_STYLE),
            yaxis=dict(title="Bleaching & Severe Share (%)", range=[0, 88], **AXIS_STYLE),
            yaxis2=dict(
                title="Mean SSTA (°C)",
                overlaying="y",
                side="right",
                showgrid=False,
                color=PALETTE["sand_gold"],
                range=[-0.8, 1.2],
                dtick=0.4,
                tickfont=dict(size=12, color=PALETTE["sand_gold"]),
                title_font=dict(size=13, color=PALETTE["sand_gold"]),
            ),
            legend=dict(
                orientation="h",
                y=1.03,
                yanchor="bottom",
                x=0.5,
                xanchor="center",
                font=dict(size=11.5),
            ),
        )
    )
    st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

    # Compute Pearson correlation & peak year values directly from `yearly`
    corr_df = yearly[["mean_ssta", "mean_bleach"]].dropna()
    r_val = float(corr_df["mean_ssta"].corr(corr_df["mean_bleach"])) if len(corr_df) >= 3 else 0.0
    yr_bleach = yearly.set_index("Date_Year")["mean_bleach"].to_dict()
    b_1998 = yr_bleach.get(1998, np.nan)
    b_2005 = yr_bleach.get(2005, np.nan)
    b_2016 = yr_bleach.get(2016, np.nan)

    takeaway_dropdown(
        f"Global coral bleaching erupts in synchronized pulses aligned with **El Niño warming anomalies** (*r* = {r_val:.2f} between annual mean SSTA and bleaching across 1994–2020). Major mass-bleaching spikes in the empirical record appear in **1998 ({b_1998:.1f}%)**, **2005 ({b_2005:.1f}%)**, and **2016 ({b_2016:.1f}%)**, with progressively shorter recovery windows between global heatwaves."
    )


# VIS 4 (Malvi): Habitat, Food Chain & Species Density in Coral Reef Areas
def render_vis_04_malvi_habitat(df_climate: pd.DataFrame | None):
    chapter_heading(
        "Visualization 4 — Reef Habitat & Trophic Density",
        "Why Coral Reefs Matter: Habitat Food Web & Species Density",
    )
    overall_mean_spp = 0.0
    if df_climate is not None:
        overall_mean_spp = float(df_climate["Species Observed"].dropna().mean())
        reg_density = (
            df_climate.dropna(subset=["Location", "Species Observed"])
            .groupby("Location", as_index=False)
            .agg(
                mean_species=("Species Observed", "mean"),
                max_species=("Species Observed", "max"),
                mean_sst=("SST (°C)", "mean"),
            )
            .sort_values("mean_species", ascending=True)
        )
        max_x_4 = float(reg_density["mean_species"].max()) * 1.25 if len(reg_density) else 155.0
        fig_den = go.Figure(
            go.Bar(
                y=reg_density["Location"],
                x=reg_density["mean_species"],
                orientation="h",
                marker=dict(color=PALETTE["turtle_teal"], line=dict(color=PALETTE["lagoon_blue"], width=1.1)),
                text=reg_density["mean_species"].round(1).astype(str) + " spp.",
                textposition="outside",
                cliponaxis=False,
                customdata=reg_density["max_species"],
                hovertemplate="<b>%{y}</b><br>Mean Species Observed: %{x:.1f}<br>Peak Species Count: %{customdata}<extra></extra>",
            )
        )
        fig_den.update_layout(
            **make_layout(
                height=310,
                margin=dict(l=15, r=55, t=54, b=44),
                title=dict(text="Species Density Across Major Coral Reef Provinces (Benchmark Dataset)", y=0.95, font=dict(size=14)),
                xaxis=dict(title="Mean Marine Species Observed per Survey", range=[0, max_x_4], **AXIS_STYLE),
                yaxis=dict(title="", automargin=True, **AXIS_STYLE),
            )
        )
        st.plotly_chart(fig_den, use_container_width=True, config={"displayModeBar": False})

    render_reef_network_tank()
    takeaway_dropdown(
        f"Coral reefs act as dense biological nurseries supporting an average of **{overall_mean_spp:.1f} co-occurring species per survey** in the ocean climate benchmark dataset. In the conceptual trophic cascade simulation above, bleaching above **30%** degrades stony coral structure first—eliminating obligate coral dwellers before cascading upward to herbivores and apex predators."
    )


# VIS 5 (Claire): Bleaching Compared to Species Abundance / Richness (e.g. Great Barrier Reef)
def render_vis_05_claire(df_climate: pd.DataFrame | None):
    chapter_heading(
        "Visualization 5 — Biodiversity & Bleaching Severity",
        "Bleaching Compared to Species Richness Across Reefs (Including Great Barrier Reef)",
    )
    if df_climate is None:
        st.warning("Dataset realistic_ocean_climate_dataset.csv not found.")
        return

    clim_valid = df_climate.dropna(subset=["Species Observed", "Location"]).copy()
    clim_valid["Severity_Clean"] = clim_valid["Bleaching Severity"].fillna("None").astype(str)
    clim_valid["Location"] = clim_valid["Location"].astype(str)

    severity_order_master = ["None", "Low", "Medium", "Moderate", "High", "Severe"]
    sev_order = [s for s in severity_order_master if s in clim_valid["Severity_Clean"].unique()]
    sev_order += sorted([s for s in clim_valid["Severity_Clean"].unique() if s not in sev_order])

    sev_color_map = {
        "None": PALETTE["turtle_teal"],
        "Low": PALETTE["lagoon_blue"],
        "Medium": PALETTE["sand_gold"],
        "Moderate": PALETTE["sand_gold"],
        "High": PALETTE["coral_pink"],
        "Severe": PALETTE["coral_rose"],
    }
    for s in sev_order:
        sev_color_map.setdefault(s, PALETTE["slate"])

    locations_list = sorted(clim_valid["Location"].unique())
    default_idx = locations_list.index("Great Barrier Reef") + 1 if "Great Barrier Reef" in locations_list else 0
    region_options = ["All Regions"] + locations_list
    selected_region = st.selectbox(
        "Inspect specific reef region (default: Great Barrier Reef):",
        region_options,
        index=default_idx,
        key="v5_region",
    )
    sub_clim = (
        clim_valid
        if selected_region == "All Regions"
        else clim_valid[clim_valid["Location"] == selected_region]
    )

    col5a, col5b = st.columns([1.1, 1.25])
    with col5a:
        fig5_box = go.Figure()
        for sev in sev_order:
            sub_s = sub_clim[sub_clim["Severity_Clean"] == sev]
            if not sub_s.empty:
                fig5_box.add_trace(
                    go.Box(
                        x=sub_s["Severity_Clean"],
                        y=sub_s["Species Observed"],
                        name=sev,
                        marker_color=sev_color_map[sev],
                        boxmean=True,
                        boxpoints="outliers",
                        hovertemplate=f"<b>Severity: {sev}</b><br>Species Observed: %{{y}}<extra></extra>",
                    )
                )
        fig5_box.update_layout(
            **make_layout(
                height=445,
                margin=dict(l=55, r=25, t=82, b=52),
                title=dict(text=f"Species Richness by Bleaching ({selected_region})", y=0.95, font=dict(size=14)),
                xaxis=dict(
                    title="Bleaching Severity",
                    categoryorder="array",
                    categoryarray=sev_order,
                    **AXIS_STYLE,
                ),
                yaxis=dict(title="Species Observed (Count)", **AXIS_STYLE),
                showlegend=False,
            )
        )
        st.plotly_chart(fig5_box, use_container_width=True, config={"displayModeBar": False})

    with col5b:
        reg_comp = (
            clim_valid.assign(
                Is_Bleached=clim_valid["Severity_Clean"].isin(["Medium", "Moderate", "High", "Severe"])
            )
            .groupby(["Location", "Is_Bleached"], as_index=False)
            .agg(mean_species=("Species Observed", "mean"))
        )
        piv = reg_comp.pivot(index="Location", columns="Is_Bleached", values="mean_species").fillna(0.0)
        if False not in piv.columns:
            piv[False] = 0.0
        if True not in piv.columns:
            piv[True] = 0.0
        piv = piv.sort_values(by=False, ascending=True)

        fig5_reg = go.Figure()
        fig5_reg.add_trace(
            go.Bar(
                y=piv.index,
                x=piv[False],
                name="None / Low Bleaching",
                orientation="h",
                marker_color=PALETTE["turtle_teal"],
                text=piv[False].round(1),
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b> (None / Low)<br>Mean Species: %{x:.1f}<extra></extra>",
            )
        )
        fig5_reg.add_trace(
            go.Bar(
                y=piv.index,
                x=piv[True],
                name="Medium–High Bleaching",
                orientation="h",
                marker_color=PALETTE["coral_pink"],
                text=piv[True].round(1),
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b> (Medium–High)<br>Mean Species: %{x:.1f}<extra></extra>",
            )
        )
        max_sp = float(max(piv[False].max(), piv[True].max())) * 1.24 if len(piv) else 180.0
        fig5_reg.update_layout(
            **make_layout(
                height=445,
                barmode="group",
                margin=dict(l=15, r=38, t=82, b=52),
                title=dict(text="Mean Species Count by Region & Bleaching State", y=0.95, font=dict(size=14)),
                xaxis=dict(title="Mean Species Observed", range=[0, max_sp], **AXIS_STYLE),
                yaxis=dict(title="", automargin=True, **AXIS_STYLE),
                legend=dict(
                    orientation="h",
                    y=1.03,
                    yanchor="bottom",
                    x=0.5,
                    xanchor="center",
                    font=dict(size=11.5),
                ),
            )
        )
        st.plotly_chart(fig5_reg, use_container_width=True, config={"displayModeBar": False})

    unbleached_mean = float(clim_valid.loc[clim_valid["Severity_Clean"] == "None", "Species Observed"].mean())
    bleached_mean = float(
        clim_valid.loc[
            clim_valid["Severity_Clean"].isin(["Medium", "Moderate", "High", "Severe"]), "Species Observed"
        ].mean()
    )

    takeaway_dropdown(
        f"Across all regions in the ocean climate dataset, unbleached reefs (`None`) maintain the highest biodiversity (**{unbleached_mean:.1f} species** on average), whereas **Medium–High bleaching** drops mean richness to **{bleached_mean:.1f} species** across major provinces such as the **Great Barrier Reef**, **Red Sea**, and **Coral Triangle**."
    )


# VIS 6 (Sietske): Why Coral Reefs Matter for Humans — Coastal Protection & Nearshore Exposure
def render_vis_06_sietske(df_global: pd.DataFrame | None):
    chapter_heading(
        "Visualization 6 — Coastal Protection & Human Proximity",
        "Why Coral Reefs Are Important for Humans: Wave Buffer & Nearshore Proximity",
    )
    if df_global is None:
        st.warning("Dataset global_bleaching_environmental.csv not found.")
        return

    col6a, col6b, col6c = st.columns(3)

    with col6a:
        shore_df = df_global.dropna(subset=["Distance_to_Shore", "Percent_Bleaching"]).query("Distance_to_Shore >= 0").copy()
        shore_df["Shore_Zone"] = pd.cut(
            shore_df["Distance_to_Shore"],
            bins=[-1, 250, 1000, 5000, 20000, np.inf],
            labels=["<250m (Fringing)", "250m–1km", "1–5km", "5–20km", ">20km (Offshore)"],
        )
        shore_agg = (
            shore_df.groupby("Shore_Zone", observed=False)
            .agg(surveys=("Percent_Bleaching", "size"), mean_bleach=("Percent_Bleaching", "mean"))
            .reset_index()
        )
        fig6_sh = go.Figure(
            go.Bar(
                x=shore_agg["Shore_Zone"].astype(str),
                y=shore_agg["surveys"],
                marker_color=PALETTE["coral_pink"],
                text=shore_agg["surveys"].apply(lambda v: f"{v:,}"),
                textposition="outside",
                cliponaxis=False,
                customdata=shore_agg["mean_bleach"],
                hovertemplate="<b>%{x}</b><br>Reef Sites: %{y:,}<br>Mean Bleaching: %{customdata:.1f}%<extra></extra>",
            )
        )
        fig6_sh.update_layout(
            **make_layout(
                height=410,
                margin=dict(l=48, r=18, t=62, b=52),
                title=dict(text="Proximity to Human Coastlines", y=0.95, font=dict(size=13.5)),
                xaxis=dict(title="Distance from Shore", **AXIS_STYLE),
                yaxis=dict(title="Monitored Reefs (Count)", range=[0, float(shore_agg["surveys"].max()) * 1.24], **AXIS_STYLE),
            )
        )
        st.plotly_chart(fig6_sh, use_container_width=True, config={"displayModeBar": False})

    with col6b:
        if "Exposure" in df_global.columns:
            exp_agg = (
                df_global[df_global["Exposure"].isin(["Exposed", "Sometimes", "Sheltered"])]
                .dropna(subset=["Percent_Bleaching"])
                .groupby("Exposure")
                .agg(mean_bleach=("Percent_Bleaching", "mean"), surveys=("Percent_Bleaching", "size"))
                .reindex(["Exposed", "Sometimes", "Sheltered"])
                .reset_index()
            )
            fig6_exp = go.Figure(
                go.Bar(
                    x=exp_agg["Exposure"],
                    y=exp_agg["mean_bleach"],
                    marker_color=[PALETTE["coral_rose"], PALETTE["sand_gold"], PALETTE["turtle_teal"]],
                    text=exp_agg["mean_bleach"].round(1).astype(str) + "%",
                    textposition="outside",
                    cliponaxis=False,
                    customdata=exp_agg["surveys"],
                    hovertemplate="<b>%{x} Wave Zone</b><br>Mean Bleaching: %{y:.1f}%<br>Surveys: %{customdata:,}<extra></extra>",
                )
            )
            fig6_exp.update_layout(
                **make_layout(
                    height=410,
                    margin=dict(l=48, r=18, t=62, b=52),
                    title=dict(text="Wave Energy Absorption & Bleaching", y=0.95, font=dict(size=13.5)),
                    xaxis=dict(title="Wave Exposure Regime", **AXIS_STYLE),
                    yaxis=dict(title="Mean Bleaching (%)", range=[0, float(exp_agg["mean_bleach"].max()) * 1.26], **AXIS_STYLE),
                )
            )
            st.plotly_chart(fig6_exp, use_container_width=True, config={"displayModeBar": False})

    with col6c:
        dep_df = df_global.dropna(subset=["Depth_m", "Percent_Bleaching"]).query("0 < Depth_m <= 35").copy()
        dep_df["Depth_Band"] = pd.cut(
            dep_df["Depth_m"],
            bins=[0, 3, 6, 10, 15, 25, 35],
            labels=["0–3m", "3–6m", "6–10m", "10–15m", "15–25m", "25–35m"],
        )
        dep_agg = (
            dep_df.groupby("Depth_Band", observed=False)
            .agg(mean_bleach=("Percent_Bleaching", "mean"))
            .reset_index()
        )
        fig6_dep = go.Figure(
            go.Bar(
                x=dep_agg["Depth_Band"].astype(str),
                y=dep_agg["mean_bleach"],
                marker_color=PALETTE["lagoon_blue"],
                text=dep_agg["mean_bleach"].round(1).astype(str) + "%",
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>Depth %{x}</b><br>Mean Bleaching: %{y:.1f}%<extra></extra>",
            )
        )
        fig6_dep.update_layout(
            **make_layout(
                height=410,
                margin=dict(l=48, r=18, t=62, b=52),
                title=dict(text="Shallow Reef Crest & Fishery Depth", y=0.95, font=dict(size=13.5)),
                xaxis=dict(title="Reef Depth Band (m)", **AXIS_STYLE),
                yaxis=dict(title="Mean Bleaching (%)", range=[0, float(dep_agg["mean_bleach"].max()) * 1.24], **AXIS_STYLE),
            )
        )
        st.plotly_chart(fig6_dep, use_container_width=True, config={"displayModeBar": False})

    nearshore_pct = (shore_df["Distance_to_Shore"] <= 1000).mean() * 100.0
    shallow_pct = (dep_df["Depth_m"] <= 10).mean() * 100.0

    takeaway_dropdown(
        f"**{nearshore_pct:.1f}%** of distance-logged coral reefs sit within **≤ 1 km of human shorelines** and **{shallow_pct:.1f}%** of depth-logged reefs lie in **shallow (≤ 10 m) waters**—forming a natural coastal breakwater that buffers shorelines from wave energy while sustaining nearshore fisheries and tourism."
    )


# VIS 7 (Anas): Reef Resilience Quadrant + Clean Editorial World Map
def render_vis_07_anas(df_global: pd.DataFrame | None):
    chapter_heading(
        "Visualization 7 — Restoration Outlook",
        "Restoration Outlook: Reef Resilience Quadrant & Global Priority Map",
    )
    if df_global is None:
        st.warning("Dataset global_bleaching_environmental.csv not found.")
        return

    region_col = next(
        (c for c in ["Realm_Name", "Ocean_Name", "Ecoregion_Name"] if c in df_global.columns),
        None,
    )
    if region_col is None:
        st.warning("Regional column (Realm_Name / Ocean_Name) not found in dataset.")
        return

    clean_df = df_global.dropna(
        subset=[region_col, "SSTA_DHW", "Percent_Bleaching", "Latitude_Degrees", "Longitude_Degrees"]
    ).copy()
    clean_df[region_col] = clean_df[region_col].astype(str).str.strip()
    clean_df = clean_df[
        ~clean_df[region_col].str.lower().isin(["nan", "none", "unknown", ""])
    ]

    agg = (
        clean_df.groupby(region_col)
        .agg(
            mean_dhw=("SSTA_DHW", "mean"),
            mean_bleach=("Percent_Bleaching", "mean"),
            severe_share=("Percent_Bleaching", lambda s: (s >= 30).mean() * 100.0),
            records=("Percent_Bleaching", "size"),
        )
        .reset_index()
    )
    agg = agg[agg["records"] >= 30].sort_values("records", ascending=False).reset_index(drop=True)

    if agg.empty:
        st.warning("Not enough regional survey records to plot resilience quadrants.")
        return

    x_mid = float(agg["mean_dhw"].median())
    y_mid = float(agg["mean_bleach"].median())

    def classify_quadrant(row):
        high_heat = row["mean_dhw"] >= x_mid
        high_bleach = row["mean_bleach"] >= y_mid
        if high_heat and not high_bleach:
            return "Thermal Refugia"
        if high_heat and high_bleach:
            return "Critical Priority"
        if not high_heat and high_bleach:
            return "Locally Vulnerable"
        return "Stable Baseline"

    agg["Quadrant"] = agg.apply(classify_quadrant, axis=1)

    quad_meta = {
        "Thermal Refugia": {
            "color": PALETTE["turtle_teal"],
            "tint": "rgba(63, 166, 155, 0.13)",
            "desc": "High Heat, Low Bleaching → Prime Seed Banks",
        },
        "Critical Priority": {
            "color": PALETTE["coral_rose"],
            "tint": "rgba(217, 91, 117, 0.13)",
            "desc": "High Heat, High Bleaching → Cut Emissions Urgently",
        },
        "Locally Vulnerable": {
            "color": PALETTE["sand_gold"],
            "tint": "rgba(229, 190, 120, 0.11)",
            "desc": "Lower Heat, High Bleaching → Curb Local Pollution",
        },
        "Stable Baseline": {
            "color": PALETTE["lagoon_blue"],
            "tint": "rgba(116, 194, 225, 0.11)",
            "desc": "Lower Heat, Lower Bleaching → Protect & Conserve",
        },
    }

    focus_choice = st.radio(
        "Highlight restoration zone across both charts:",
        ["All Zones", "Thermal Refugia", "Critical Priority", "Locally Vulnerable", "Stable Baseline"],
        horizontal=True,
        key="v7_spotlight",
    )

    legend_items_html = "".join(
        f"""
        <div style="display:inline-flex; align-items:center; gap:7px; margin-right:18px;
                    opacity:{'1.0' if focus_choice in ('All Zones', q) else '0.35'};">
            <span style="width:10px; height:10px; border-radius:50%; background:{meta['color']}; display:inline-block;"></span>
            <span style="font-size:0.80rem; font-weight:700; color:#fdf6f0;">{q}:</span>
            <span style="font-size:0.78rem; color:#b8d4f0;">{meta['desc']}</span>
        </div>
        """
        for q, meta in quad_meta.items()
    )
    st.markdown(
        f"""
        <div style="background:#10488c; border:1px solid #2a69b0; border-radius:10px;
                    padding:9px 14px; margin-bottom:10px; display:flex; flex-wrap:wrap; gap:6px 0;">
            {legend_items_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    geo_hints = {
        "Central Indo-Pacific": "Coral Triangle & GBR",
        "Western Indo-Pacific": "Red Sea & Maldives",
        "Tropical Atlantic": "Caribbean & Bahamas",
        "Eastern Indo-Pacific": "Hawaii & Polynesia",
        "Tropical Eastern Pacific": "Galápagos & Panama",
        "Temperate Northern Pacific": "Japan & E. China Sea",
        "Temperate Australasia": "S. Australia & NZ",
    }

    col7_left, col7_right = st.columns([1.08, 1.15])

    # --- PANEL KIRI: 4-QUADRANT BUBBLE CHART ---
    with col7_left:
        max_records = float(agg["records"].max())
        sizeref = 2.0 * max_records / (36.0 ** 2)

        x_lo, x_hi = 1.0, 28.0
        y_lo, y_hi = 2.5, 58.0

        fig7 = go.Figure()

        quad_boxes = [
            ("Thermal Refugia", x_mid, x_hi, y_lo, y_mid),
            ("Critical Priority", x_mid, x_hi, y_mid, y_hi),
            ("Locally Vulnerable", x_lo, x_mid, y_mid, y_hi),
            ("Stable Baseline", x_lo, x_mid, y_lo, y_mid),
        ]
        for q_name, bx0, bx1, by0, by1 in quad_boxes:
            is_dim = focus_choice not in ("All Zones", q_name)
            fig7.add_shape(
                type="rect",
                xref="x",
                yref="y",
                x0=bx0,
                x1=bx1,
                y0=by0,
                y1=by1,
                fillcolor=quad_meta[q_name]["tint"],
                opacity=0.25 if is_dim else 1.0,
                line_width=0,
                layer="below",
            )

        fig7.add_vline(
            x=x_mid,
            line_width=1.3,
            line_dash="dash",
            line_color="rgba(253, 246, 240, 0.35)",
        )
        fig7.add_hline(
            y=y_mid,
            line_width=1.3,
            line_dash="dash",
            line_color="rgba(253, 246, 240, 0.35)",
        )

        for q_name, meta in quad_meta.items():
            sub = agg[agg["Quadrant"] == q_name]
            if sub.empty:
                continue
            is_dim = focus_choice not in ("All Zones", q_name)
            fig7.add_trace(
                go.Scatter(
                    x=sub["mean_dhw"],
                    y=sub["mean_bleach"],
                    mode="markers",
                    name=q_name,
                    text=sub[region_col],
                    marker=dict(
                        size=sub["records"],
                        sizemode="area",
                        sizeref=sizeref,
                        sizemin=13,
                        color=meta["color"],
                        opacity=0.22 if is_dim else 0.92,
                        line=dict(color="#092c59", width=1.4),
                    ),
                    customdata=np.stack([sub["records"], sub["severe_share"]], axis=-1),
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Heat Stress (DHW): %{x:.2f} °C-weeks<br>"
                        "Mean Bleaching: %{y:.1f}%<br>"
                        "Severe Reefs (≥30%): %{customdata[1]:.1f}%<br>"
                        "Surveys: %{customdata[0]:,}<extra></extra>"
                    ),
                )
            )

        custom_label_offsets = {
            "Eastern Indo-Pacific": (18, -32),
            "Tropical Atlantic": (0, -36),
            "Central Indo-Pacific": (-48, 28),
            "Temperate Australasia": (54, -28),
            "Western Indo-Pacific": (42, 30),
            "Temperate Northern Pacific": (10, -32),
            "Tropical Eastern Pacific": (-36, 34),
        }

        for idx, row in agg.iterrows():
            r_name = str(row[region_col])
            q_name = row["Quadrant"]
            is_dim = focus_choice not in ("All Zones", q_name)
            hint = geo_hints.get(r_name, "")
            label_html = (
                f"<b>{r_name}</b><br><span style='font-size:9.5px; color:#b8d4f0;'>{hint}</span>"
                if hint
                else f"<b>{r_name}</b>"
            )
            ax_off, ay_off = custom_label_offsets.get(
                r_name, (0, -28 if idx % 2 == 0 else 28)
            )
            fig7.add_annotation(
                x=row["mean_dhw"],
                y=row["mean_bleach"],
                text=label_html,
                showarrow=True,
                arrowhead=0,
                arrowwidth=1.0,
                arrowcolor="rgba(253, 246, 240, 0.45)",
                ax=ax_off,
                ay=ay_off,
                opacity=0.28 if is_dim else 1.0,
                font=dict(size=10.5, color=PALETTE["cream"]),
            )

        fig7.update_layout(
            **make_layout(
                height=460,
                margin=dict(l=64, r=20, t=52, b=54),
                title=dict(
                    text="Thermal Stress vs. Bleaching Quadrant",
                    x=0.0,
                    xanchor="left",
                    y=0.96,
                    font=dict(size=13.5),
                ),
                xaxis=dict(
                    title="Mean Heat Stress — DHW (°C-weeks, log scale)",
                    type="log",
                    range=[np.log10(x_lo), np.log10(x_hi)],
                    tickmode="array",
                    tickvals=[1.5, 2, 3, 4, 6, 10, 15, 20],
                    ticktext=["1.5", "2", "3", "4", "6", "10", "15", "20"],
                    **AXIS_STYLE,
                ),
                yaxis=dict(
                    title="Mean Bleaching (%, log scale)",
                    type="log",
                    range=[np.log10(y_lo), np.log10(y_hi)],
                    tickmode="array",
                    tickvals=[3, 5, 8, 12, 20, 30, 45],
                    ticktext=["3%", "5%", "8%", "12%", "20%", "30%", "45%"],
                    **AXIS_STYLE,
                ),
                showlegend=False,
            )
        )
        st.plotly_chart(fig7, use_container_width=True, config={"displayModeBar": False})

    # --- PANEL KANAN: PETA DUNIA MINIMALIS & PROPORSIONAL ---
    with col7_right:
        realm_to_quad = dict(zip(agg[region_col], agg["Quadrant"]))
        map_df = clean_df[clean_df[region_col].isin(realm_to_quad.keys())].copy()
        map_df["Quadrant"] = map_df[region_col].map(realm_to_quad)

        group_cols = [region_col, "Quadrant"]
        if "Ecoregion_Name" in map_df.columns:
            group_cols.append("Ecoregion_Name")

        geo_pts = (
            map_df.groupby(group_cols, as_index=False)
            .agg(
                lat=("Latitude_Degrees", "mean"),
                lon=("Longitude_Degrees", "mean"),
                mean_bleach=("Percent_Bleaching", "mean"),
                mean_dhw=("SSTA_DHW", "mean"),
                surveys=("Percent_Bleaching", "size"),
            )
        )

        fig_map = go.Figure()

        lons_ref = list(range(-180, 181, 15))
        for lat_ref in [23.44, -23.44]:
            fig_map.add_trace(
                go.Scattergeo(
                    lat=[lat_ref] * len(lons_ref),
                    lon=lons_ref,
                    mode="lines",
                    line=dict(color="rgba(184, 212, 240, 0.22)", width=1.0, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        for q_name, meta in quad_meta.items():
            sub_m = geo_pts[geo_pts["Quadrant"] == q_name]
            if sub_m.empty:
                continue
            is_dim = focus_choice not in ("All Zones", q_name)
            hover_name = sub_m["Ecoregion_Name"] if "Ecoregion_Name" in sub_m.columns else sub_m[region_col]
            fig_map.add_trace(
                go.Scattergeo(
                    lat=sub_m["lat"],
                    lon=sub_m["lon"],
                    mode="markers",
                    name=q_name,
                    text=hover_name,
                    marker=dict(
                        size=np.clip(np.sqrt(sub_m["surveys"]) * 0.45, 5, 11.5),
                        color=meta["color"],
                        opacity=0.14 if is_dim else 0.90,
                        line=dict(color="#092c59", width=0.7),
                    ),
                    customdata=np.stack(
                        [sub_m[region_col], sub_m["mean_dhw"], sub_m["mean_bleach"]], axis=-1
                    ),
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Region: %{customdata[0]}<br>"
                        "Mean DHW: %{customdata[1]:.2f} °C-weeks | Bleaching: %{customdata[2]:.1f}%<extra></extra>"
                    ),
                )
            )

        ocean_labels = [
            (-155, 16, "HAWAII"),
            (-76, 13, "CARIBBEAN"),
            (-96, -5, "GALÁPAGOS"),
            (38, 26, "RED SEA"),
            (74, -6, "INDIAN OCEAN"),
            (126, -12, "CORAL TRIANGLE"),
            (153, -24, "GBR"),
        ]
        fig_map.add_trace(
            go.Scattergeo(
                lon=[x[0] for x in ocean_labels],
                lat=[x[1] for x in ocean_labels],
                mode="text",
                text=[x[2] for x in ocean_labels],
                textfont=dict(size=9, color="rgba(184, 212, 240, 0.65)", family="Plus Jakarta Sans, sans-serif"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        fig_map.update_geos(
            projection_type="natural earth",
            projection_scale=1.18,
            center=dict(lat=2, lon=25),
            showocean=True,
            oceancolor="#092c59",
            showland=True,
            landcolor="#155096",
            showcountries=False,
            showlakes=False,
            coastlinecolor="rgba(184, 212, 240, 0.42)",
            coastlinewidth=0.75,
            lataxis=dict(showgrid=False),
            lonaxis=dict(showgrid=False),
            showframe=False,
            bgcolor="#092c59",
        )
        fig_map.update_layout(
            **make_layout(
                height=460,
                margin=dict(l=8, r=8, t=48, b=8),
                title=dict(
                    text="Geographic Distribution of Restoration Zones",
                    x=0.02,
                    xanchor="left",
                    y=0.96,
                    font=dict(size=13.5),
                ),
                showlegend=False,
            )
        )
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

    refugia_df = agg[agg["Quadrant"] == "Thermal Refugia"].sort_values("mean_bleach")
    critical_df = agg[agg["Quadrant"] == "Critical Priority"].sort_values("mean_bleach", ascending=False)

    top_refugia = refugia_df.iloc[0] if not refugia_df.empty else agg.sort_values("mean_bleach").iloc[0]
    top_critical = critical_df.iloc[0] if not critical_df.empty else agg.sort_values("mean_bleach", ascending=False).iloc[0]

    c7_1, c7_2, c7_3 = st.columns(3)
    c7_1.metric(
        "Top Thermal Refugium (Seed Bank)",
        str(top_refugia[region_col]),
        f"{top_refugia['mean_bleach']:.1f}% bleaching @ {top_refugia['mean_dhw']:.2f} DHW",
        delta_color="off",
    )
    c7_2.metric(
        "Highest-Risk Region",
        str(top_critical[region_col]),
        f"{top_critical['mean_bleach']:.1f}% bleaching @ {top_critical['mean_dhw']:.2f} DHW",
        delta_color="inverse",
    )
    c7_3.metric(
        "Quadrant Thresholds (Median)",
        f"{x_mid:.2f} DHW / {y_mid:.1f}%",
        "Bubble size = survey count",
        delta_color="off",
    )

    takeaway_dropdown(
        f"Combining the resilience quadrant with the global map pinpoints where each restoration strategy applies: **Thermal Refugia** (teal, led by **{top_refugia[region_col]}** at **{top_refugia['mean_bleach']:.1f}%** bleaching despite **{top_refugia['mean_dhw']:.2f} °C-weeks** of heat stress) act as natural **seed banks**, **Locally Vulnerable** reefs (yellow, such as the **Coral Triangle** and **Caribbean**) benefit most from curbing local runoff and overfishing, while **Critical Priority** zones (red, led by **{top_critical[region_col]}** at **{top_critical['mean_bleach']:.1f}%** bleaching) require urgent global emission cuts."
    )


# PAGE 8: INTERACTIVE ANIMATION (3 TABS: NETWORK + HISTORICAL REPLAY + 5/10-YR SIMULATOR)
def render_reef_lab_08(df_global: pd.DataFrame | None):
    chapter_heading(
        "Interactive Simulation — Live Reef Explorer",
        "Interactive Reef Animation: Food Web, Historical Replay & Simulator",
    )

    tab_net, tab_hist, tab_sim = st.tabs(
        [
            "Bleaching Stages & Reef Food Web (0–100%)",
            "Historical Reef Replay (1980–2020)",
            "5 & 10-Year Ocean Simulator",
        ]
    )

    with tab_net:
        render_reef_network_tank()

    with tab_hist:
        yearly_summary = get_global_timeline_data(df_global)
        if yearly_summary is not None and not yearly_summary.empty:
            yearly_pack = {}
            for _, r in yearly_summary.iterrows():
                y_int = int(r["Year"])
                b_val, s_val, w_val = (
                    float(r["mean_bleaching"]),
                    float(r["pct_severe"]),
                    float(r["pct_world_bleached"]),
                )
                d_idx = min(100.0, max(0.0, b_val * 1.7 + s_val * 0.45))
                st_txt = (
                    "Healthy Baseline Symbiosis"
                    if d_idx < 25
                    else ("Widespread Thermal Bleaching" if d_idx < 65 else "Catastrophic Mass Bleaching")
                )
                yearly_pack[y_int] = {
                    "b": round(b_val, 1),
                    "s": round(s_val, 1),
                    "w": round(w_val, 1),
                    "d": round(d_idx, 1),
                    "ssta": f"{r['mean_ssta']:+.2f} °C" if pd.notna(r["mean_ssta"]) else "N/A",
                    "dhw": f"{r['mean_dhw']:.1f} DHW" if pd.notna(r["mean_dhw"]) else "N/A",
                    "status": st_txt,
                }
            years_list = sorted(list(yearly_pack.keys()))
            default_yr = 1998 if 1998 in years_list else years_list[0]
            rec0 = yearly_pack[default_yr]

            tl_js = f"""
            const data = {json.dumps(yearly_pack)};
            const years = {json.dumps(years_list)};
            let idx = years.indexOf({default_yr}), playing = false, timer = null;
            function updateVisual(i) {{
              idx = i; const yr = years[i], r = data[yr];
              document.getElementById("tank-disp").innerText = yr;
              document.getElementById("tank-slider").value = i;
              document.getElementById("hud-title").innerText = "Year " + yr + " Global Reef State";
              document.getElementById("hud-sub").innerText = "Sites Affected: " + r.w + "% | Mean Bleaching: " + r.b + "%";
              document.getElementById("hud-status").innerText = r.status;
              document.getElementById("kpi-w").innerText = r.w + "%";
              document.getElementById("kpi-b").innerText = r.b + "%";
              document.getElementById("kpi-s").innerText = r.s + "%";
              document.getElementById("kpi-h").innerText = r.ssta + " (" + r.dhw + ")";
              const g = document.getElementById("hud-gauge-fill");
              g.style.width = r.w + "%";
              g.style.background = r.w < 35 ? "#3fa69b" : (r.w < 70 ? "#e5be78" : "#d95b75");
              paintReefColors(r.d);
            }}
            function pause() {{ playing = false; const b = document.getElementById("btn-play"); b.innerText = "Play Timeline"; b.style.background = "#ffb8c6"; if (timer) clearInterval(timer); timer = null; }}
            function togglePlay() {{
              if (!playing) {{ playing = true; const b = document.getElementById("btn-play"); b.innerText = "Pause"; b.style.background = "#d95b75"; timer = setInterval(() => updateVisual((idx + 1) % years.length), 1800); }}
              else pause();
            }}
            function onSliderDrag(v) {{ pause(); updateVisual(parseInt(v, 10)); }}
            function jumpToYear(yr) {{ pause(); const i = years.indexOf(yr); if (i >= 0) updateVisual(i); }}
            updateVisual(idx);
            """
            render_reef_tank(
                height_px=575,
                tank_height_px=415,
                init_title=f"Year {default_yr} Global Reef State",
                init_sub=f"Sites Affected: {rec0['w']}% | Mean Bleaching: {rec0['b']}%",
                init_status=rec0["status"],
                init_gauge_pct=rec0["w"],
                play_label="Play Timeline",
                slider_max=len(years_list) - 1,
                slider_step=1,
                slider_val=years_list.index(default_yr),
                disp_text=str(default_yr),
                quick_label="Key Events:",
                quick_buttons=[
                    ("1998 Super El Niño", "jumpToYear(1998)"),
                    ("2002 Pan-Pacific", "jumpToYear(2002)"),
                    ("2005 Caribbean", "jumpToYear(2005)"),
                    ("2010 Global Pulse", "jumpToYear(2010)"),
                    ("2016 Third Global", "jumpToYear(2016)"),
                    ("2018 Recovery", "jumpToYear(2018)"),
                ],
                kpi_cards=[
                    ("kpi-w", "Sites Affected (>0%)", f"{rec0['w']}%"),
                    ("kpi-b", "Mean Bleaching", f"{rec0['b']}%"),
                    ("kpi-s", "Severe Reefs (≥30%)", f"{rec0['s']}%"),
                    ("kpi-h", "Heat Anomaly / DHW", f"{rec0['ssta']}"),
                ],
                custom_js_logic=tl_js,
            )

    with tab_sim:
        presets = {
            "Tropical Sanctuary": dict(temp=26.4, ph=8.12, enso=8, lanina=4, turb=1.5, do=7.2),
            "2016 Super El Niño": dict(temp=29.8, ph=7.96, enso=3, lanina=10, turb=4.5, do=5.2),
            "Acidic & Murky Coast": dict(temp=28.6, ph=7.84, enso=5, lanina=8, turb=8.5, do=4.4),
            "La Niña Cooling Relief": dict(temp=27.8, ph=8.08, enso=6, lanina=2, turb=2.0, do=6.8),
        }
        for p_col, (p_name, p_vals) in zip(st.columns(4), presets.items()):
            if p_col.button(p_name, key=f"preset_stage_{p_name}", use_container_width=True):
                st.session_state.update(
                    {
                        "sim_temp_stage": p_vals["temp"],
                        "sim_ph_stage": p_vals["ph"],
                        "sim_enso_stage": p_vals["enso"],
                        "sim_lanina_stage": p_vals["lanina"],
                        "sim_turb_stage": p_vals["turb"],
                        "sim_do_stage": p_vals["do"],
                    }
                )

        def status_badge(ok_cond: bool, warn_cond: bool, ok_txt: str, warn_txt: str, bad_txt: str):
            cls, txt = (
                ("badge-safe", ok_txt)
                if ok_cond
                else (("badge-warn", warn_txt) if warn_cond else ("badge-danger", bad_txt))
            )
            st.markdown(f'<div class="{cls}">{txt}</div>', unsafe_allow_html=True)

        col_sim_ctrl, col_sim_view = st.columns([1.05, 1.5])
        with col_sim_ctrl:
            st.markdown("<div class='sim-panel'>", unsafe_allow_html=True)
            st.markdown("<h3 style='margin:0 0 8px 0;'>Ocean Stress Parameters</h3>", unsafe_allow_html=True)

            sim_temp = st.slider("1. Baseline SST (°C):", 24.0, 33.0, 26.4, 0.2, key="sim_temp_stage")
            status_badge(sim_temp <= 28.2, sim_temp <= 29.4, "Safe: 24.0–28.2 °C", "Caution: 28.3–29.4 °C", "Danger: > 29.4 °C")

            sim_enso = st.slider("2. El Niño Return (Every N Years):", 2, 12, 8, 1, key="sim_enso_stage")
            status_badge(sim_enso >= 7, sim_enso >= 5, "Safe: Every 7–12 Yrs", "Caution: Every 5–6 Yrs", "Danger: Every 2–4 Yrs")

            sim_lanina = st.slider("3. La Niña Cooling (Every N Years):", 2, 12, 4, 1, key="sim_lanina_stage")
            status_badge(sim_lanina <= 5, sim_lanina <= 8, "Safe: Every 2–5 Yrs", "Caution: Every 6–8 Yrs", "Danger: Every 9–12 Yrs")

            sim_ph = st.slider("4. Seawater pH:", 7.70, 8.30, 8.12, 0.02, key="sim_ph_stage")
            status_badge(sim_ph >= 8.05, sim_ph >= 7.95, "Safe: 8.05–8.25 pH", "Caution: 7.95–8.04 pH", "Danger: < 7.95 pH")

            sim_turb = st.slider("5. Water Turbidity (NTU):", 0.5, 15.0, 1.5, 0.5, key="sim_turb_stage")
            status_badge(sim_turb <= 2.5, sim_turb <= 5.0, "Safe: ≤ 2.5 NTU", "Caution: 2.6–5.0 NTU", "Danger: > 5.0 NTU")

            sim_do = st.slider("6. Dissolved Oxygen (mg/L):", 3.0, 9.0, 7.2, 0.2, key="sim_do_stage")
            status_badge(sim_do >= 6.0, sim_do >= 4.5, "Safe: ≥ 6.0 mg/L", "Caution: 4.5–5.9 mg/L", "Danger: < 4.5 mg/L")

            sim_duration = st.radio(
                "Forecast Horizon:",
                [5, 10],
                horizontal=True,
                key="sim_dur_stage",
                format_func=lambda x: f"{x}-Year Trajectory",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with col_sim_view:
            sim_records = simulate_reef(sim_temp, sim_ph, sim_enso, sim_lanina, sim_turb, sim_do, years=sim_duration)
            final_rec = sim_records[-1]
            final_c, final_b, final_f = final_rec["cover"], final_rec["bleaching"], final_rec["fish"]

            sim_js = f"""
            const recs = {json.dumps(sim_records)};
            let sIdx = 0, playing = false, timer = null;
            function renderSim(i) {{
              sIdx = i; const r = recs[i];
              document.getElementById("tank-slider").value = i;
              document.getElementById("tank-disp").innerText = "Yr " + r.year;
              document.getElementById("hud-title").innerText = "Simulated Year " + r.year + " of " + recs.length;
              document.getElementById("hud-sub").innerText = "Live Coral: " + r.cover + "% | Bleaching: " + r.bleaching + "% | Fish: " + r.fish + "/100";
              document.getElementById("skpi-c").innerText = r.cover + "%";
              document.getElementById("skpi-b").innerText = r.bleaching + "%";
              document.getElementById("skpi-f").innerText = r.fish + "/100";
              document.getElementById("skpi-t").innerText = r.temp + " °C";
              const st = document.getElementById("hud-status");
              st.innerText = r.event + " (" + r.temp + " °C)";
              st.style.color = r.event.includes("El Niño") ? "#ffb8c6" : (r.event.includes("La Niña") ? "#74c2e1" : "#3fa69b");
              const g = document.getElementById("hud-gauge-fill");
              g.style.width = r.cover + "%";
              g.style.background = r.cover >= 55 ? "#3fa69b" : (r.cover >= 30 ? "#e5be78" : "#d95b75");
              paintReefColors(Math.min(100, Math.max(0, r.bleaching * 0.78 + (100 - r.cover) * 0.52)));
            }}
            function pause() {{ playing = false; const b = document.getElementById("btn-play"); b.innerText = "Replay " + recs.length + "-Yr Sim"; b.style.background = "#ffb8c6"; if (timer) clearInterval(timer); timer = null; }}
            function startSim() {{
              if (timer) clearInterval(timer); playing = true;
              const b = document.getElementById("btn-play"); b.innerText = "Pause Sim"; b.style.background = "#d95b75";
              renderSim(0);
              timer = setInterval(() => {{ if (sIdx + 1 < recs.length) renderSim(sIdx + 1); else pause(); }}, 1600);
            }}
            function togglePlay() {{ if (!playing) startSim(); else pause(); }}
            function onSliderDrag(v) {{ pause(); renderSim(parseInt(v, 10)); }}
            startSim();
            """
            render_reef_tank(
                height_px=520,
                tank_height_px=365,
                init_title=f"Simulated Year {sim_duration} of {sim_duration}",
                init_sub=f"Live Coral: {final_c}% | Bleaching: {final_b}% | Fish: {int(final_f)}/100",
                init_status=f"{final_rec['event']} ({final_rec['temp']} °C)",
                init_gauge_pct=final_c,
                play_label=f"Replay {sim_duration}-Yr Sim",
                slider_max=len(sim_records) - 1,
                slider_step=1,
                slider_val=len(sim_records) - 1,
                disp_text=f"Yr {sim_duration}",
                quick_label="",
                quick_buttons=[],
                kpi_cards=[
                    ("skpi-c", "Live Coral Cover", f"{final_c}%"),
                    ("skpi-b", "Bleaching Risk", f"{final_b}%"),
                    ("skpi-f", "Fish Index", f"{int(final_f)}/100"),
                    ("skpi-t", "Water Temp", f"{final_rec['temp']} °C"),
                ],
                custom_js_logic=sim_js,
            )

            sim_df = pd.DataFrame(sim_records)
            fig_sim = go.Figure()
            fig_sim.add_trace(
                go.Scatter(
                    x=sim_df["year"],
                    y=sim_df["cover"],
                    mode="lines+markers",
                    name="Live Coral Cover (%)",
                    line=dict(color=PALETTE["turtle_teal"], width=2.8),
                    marker=dict(size=7.5, color=PALETTE["turtle_teal"]),
                    hovertemplate="<b>Year %{x}</b><br>Live Coral: %{y:.1f}%<extra></extra>",
                )
            )
            fig_sim.add_trace(
                go.Scatter(
                    x=sim_df["year"],
                    y=sim_df["bleaching"],
                    mode="lines+markers",
                    name="Bleaching (%)",
                    line=dict(color=PALETTE["coral_pink"], width=2.2, dash="dot"),
                    marker=dict(size=6, color=PALETTE["coral_pink"]),
                    hovertemplate="<b>Year %{x}</b><br>Bleaching: %{y:.1f}%<extra></extra>",
                )
            )
            fig_sim.add_trace(
                go.Scatter(
                    x=sim_df["year"],
                    y=sim_df["fish"],
                    mode="lines+markers",
                    name="Fish Index",
                    line=dict(color=PALETTE["sand_gold"], width=2.2),
                    marker=dict(size=6, color=PALETTE["sand_gold"]),
                    hovertemplate="<b>Year %{x}</b><br>Fish Index: %{y:.0f}/100<extra></extra>",
                )
            )
            fig_sim.update_layout(
                **make_layout(
                    height=315,
                    margin=dict(l=55, r=25, t=78, b=48),
                    title=dict(text=f"{sim_duration}-Year Conceptual Trajectory", y=0.95, font=dict(size=14)),
                    xaxis=dict(title="Simulated Year", dtick=1, **AXIS_STYLE),
                    yaxis=dict(title="Score / Percentage (%)", range=[0, 108], **AXIS_STYLE),
                    legend=dict(orientation="h", y=1.03, yanchor="bottom", x=0.5, xanchor="center"),
                )
            )
            st.plotly_chart(fig_sim, use_container_width=True, config={"displayModeBar": False})

    takeaway_dropdown(
        "Coral reefs are interconnected ecological networks: **Historical Reef Replay** (Tab 2) tracks empirical global bleaching pulses from **1980–2020**, while the **Food Web** (Tab 1) and **5 & 10-Year Ocean Simulator** (Tab 3) model how thermal stress, acidification, turbidity, and low oxygen cascade from reef-building corals up to reef fish and apex predators."
    )


# ------------------------------------------------------------------------------
# MAIN APPLICATION — SINGLE STAGE MODE WITH PROGRESS BAR & PREV / NEXT CONTROLS
# ------------------------------------------------------------------------------
df_global, df_climate = load_all_datasets()

if "stage_step" not in st.session_state:
    st.session_state["stage_step"] = 0

n_surveys = f"{df_global['Percent_Bleaching'].notna().sum():,}" if df_global is not None else "0"
n_countries = f"{df_global['Country_Name'].nunique()}" if df_global is not None else "0"
n_climate = f"{len(df_climate):,}" if df_climate is not None else "0"
n_clim_regions = (
    f"{df_climate['Location'].nunique()}"
    if df_climate is not None and "Location" in df_climate.columns
    else "0"
)

st.markdown(
    """
    <div class="topbar-wrap">
        <div>
            <h1>Coral Reef Bleaching</h1>
        </div>
        <div class="topbar-team">Malvi &bull; Ahmad &bull; Ravi &bull; Anas &bull; Claire &bull; Sietske</div>
    </div>
    """,
    unsafe_allow_html=True,
)

CHAPTERS = [
    ("Vis 1: Reef Locations", lambda: render_vis_01_malvi(df_global)),
    ("Vis 2: Ocean Warming", lambda: render_vis_02_ahmad(df_global)),
    ("Vis 3: Bleaching Timeline", lambda: render_vis_03_ravi(df_global)),
    ("Vis 4: Habitat & Food Web", lambda: render_vis_04_malvi_habitat(df_climate)),
    ("Vis 5: Species Richness", lambda: render_vis_05_claire(df_climate)),
    ("Vis 6: Human Protection", lambda: render_vis_06_sietske(df_global)),
    ("Vis 7: Restoration Outlook", lambda: render_vis_07_anas(df_global)),
    ("Live Reef Animation & Simulator", lambda: render_reef_lab_08(df_global)),
]

total_pages = len(CHAPTERS)
curr_idx = max(0, min(total_pages - 1, st.session_state["stage_step"]))
st.session_state["stage_step"] = curr_idx
progress_pct = ((curr_idx + 1) / total_pages) * 100.0
curr_label = CHAPTERS[curr_idx][0]

nav_left, nav_mid, nav_right = st.columns([1.15, 4.7, 1.15])
with nav_left:
    if st.button("← Previous Page", use_container_width=True, disabled=(curr_idx == 0)):
        st.session_state["stage_step"] -= 1
        st.rerun()

with nav_mid:
    st.markdown(
        f"""
        <div class="progress-shell">
            <div class="progress-header">
                <span>Page {curr_idx + 1} of {total_pages} — {curr_label}</span>
                <span>{int(round(progress_pct))}%</span>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width: {progress_pct:.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with nav_right:
    if st.button(
        "Next Page →",
        type="primary",
        use_container_width=True,
        disabled=(curr_idx == total_pages - 1),
    ):
        st.session_state["stage_step"] += 1
        st.rerun()

CHAPTERS[curr_idx][1]()

with st.expander("Data Provenance, Methodology & Limitations"):
    st.markdown(
        f"""
- **Primary Empirical Dataset (`global_bleaching_environmental.csv`):** Biological and Chemical Oceanography Data Management Office (BCO-DMO) global coral bleaching and environmental database (1980–2020, **{n_surveys}** valid bleaching observations across **{n_countries}** countries), paired with NOAA Coral Reef Watch satellite thermal metrics (`SSTA`, `SSTA_DHW`). Used in **Visualizations 1, 2, 3, 6, 7**, and **Historical Reef Replay (Page 8)**.
- **Secondary Ocean Climate Benchmark Dataset (`realistic_ocean_climate_dataset.csv`):** Synthetic multi-region ocean climate dataset (2015–2023, **{n_climate}** observations across **{n_clim_regions}** coral reef provinces) modeling interactions between Sea Surface Temperature (`SST`), `pH Level`, `Bleaching Severity`, and `Species Observed`. Used in **Visualizations 4 & 5**.
- **Interactive Conceptual Models (Page 4 & Page 8):** The 0–100% Caribbean trophic cascade network and the 5/10-year multi-stressor simulator use parameterized ecological rules for educational scenario exploration rather than empirical time-series forecasts.
- **Sampling & Temporal Scope Notes:** Annual trend charts in **Visualizations 2 & 3** begin in **1994** (and exclude any year with `< 15` surveys) because pre-1994 records have sparse annual sample sizes that can skew single-year averages.
        """
    )
