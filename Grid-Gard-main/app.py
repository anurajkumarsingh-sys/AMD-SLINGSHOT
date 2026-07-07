"""
app.py — Grid-Guard (AMD Edge Edition)
4-Act Dashboard & Router · Sector V, Kolkata Smart-City Anomaly Platform
"""

import time
import json
import io
import base64

import numpy as np
import pandas as pd
import streamlit as st
import qrcode
from PIL import Image

from detector import (
    get_electricity_data,
    get_water_data,
    generate_live_point,
    run_detection,
    calculate_degradation_trend,
)

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Grid-Guard | Edge",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Dark Industrial CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap');

  /* ── Global Reset ── */
  html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif !important;
    background-color: #090c10 !important;
    color: #e8f4fd !important;
  }

  /* ── Typography ── */
  h1, h2, h3, h4 {
    font-family: 'Share Tech Mono', monospace !important;
    letter-spacing: 3px;
    text-transform: uppercase;
  }

  /* ── Scanline overlay ── */
  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background: repeating-linear-gradient(
      0deg,
      rgba(0,240,255,0.015) 0px,
      rgba(0,240,255,0.015) 1px,
      transparent 1px,
      transparent 4px
    );
    pointer-events: none;
    z-index: 9999;
  }

  /* ── Metric cards ── */
  div[data-testid="stMetric"] {
    background: #0d1520 !important;
    border: 1px solid #1a2d3d !important;
    border-left: 3px solid #00f0ff !important;
    border-radius: 2px !important;
    padding: 12px 16px !important;
  }
  div[data-testid="stMetric"] label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.68rem !important;
    color: #5a8fa8 !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
  }
  div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-family: 'Share Tech Mono', monospace !important;
    color: #00f0ff !important;
    font-size: 2rem !important;
  }

  /* ── Buttons ── */
  .stButton > button {
    font-family: 'Share Tech Mono', monospace !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    border: 1px solid #00f0ff !important;
    color: #00f0ff !important;
    background: transparent !important;
    border-radius: 2px !important;
    transition: all 0.2s ease !important;
  }
  .stButton > button:hover {
    background: rgba(0,240,255,0.1) !important;
    box-shadow: 0 0 20px rgba(0,240,255,0.35) !important;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: #0a0f18 !important;
    border-right: 1px solid #1a2d3d !important;
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab"] {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 1px !important;
    color: #5a8fa8 !important;
  }
  .stTabs [aria-selected="true"] {
    color: #00f0ff !important;
    border-bottom: 2px solid #00f0ff !important;
  }

  /* ── Slider ── */
  .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #00f0ff !important;
  }

  /* ── Toggle ── */
  .stToggle [data-baseweb="toggle"] {
    background: #1a2d3d !important;
  }

  /* ── Divider ── */
  hr { border-color: #1a2d3d !important; }

  /* ── Alerts ── */
  div[data-testid="stAlert"] {
    border-radius: 2px !important;
    font-family: 'Share Tech Mono', monospace !important;
  }

  /* ── Landing Hero ── */
  .gg-hero {
    text-align: center;
    padding: 60px 20px 40px;
  }
  .gg-logo {
    font-family: 'Share Tech Mono', monospace;
    font-size: 5.5rem;
    color: #00f0ff;
    letter-spacing: 12px;
    text-shadow: 0 0 40px rgba(0,240,255,0.6), 0 0 80px rgba(0,240,255,0.3);
    margin: 0;
    line-height: 1;
  }
  .gg-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.85rem;
    color: #3a6080;
    letter-spacing: 4px;
    text-transform: uppercase;
    margin-top: 12px;
  }
  .gg-tagline {
    color: #5a8fa8;
    font-size: 1.05rem;
    margin: 24px auto 40px;
    max-width: 560px;
    line-height: 1.6;
  }
  .gg-panel {
    background: #0d1520;
    border: 1px solid #1a2d3d;
    border-top: 2px solid #00f0ff;
    border-radius: 2px;
    padding: 28px 32px;
    margin-bottom: 24px;
  }
  .gg-section-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #3a6080;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 16px;
    display: block;
  }
  .status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #00f0ff;
    box-shadow: 0 0 8px #00f0ff;
    margin-right: 8px;
    animation: pulse 1.5s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.3; }
  }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ───────────────────────────────────────────────────────
if "view"     not in st.session_state: st.session_state.view     = "landing"
if "elect_on" not in st.session_state: st.session_state.elect_on = True
if "water_on" not in st.session_state: st.session_state.water_on = True


# ── Helpers ──────────────────────────────────────────────────────────────────
def make_qr_b64(payload: dict) -> str:
    """Encode a dict as a QR code PNG and return a base64 data-URI."""
    qr = qrcode.QRCode(version=1, box_size=6, border=2,
                       error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(json.dumps(payload))
    qr.make(fit=True)
    img = qr.make_image(fill_color="#00f0ff", back_color="#090c10")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


# ════════════════════════════════════════════════════════════════════════════
# ACT 1 — Landing Page
# ════════════════════════════════════════════════════════════════════════════
def render_landing():
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown("""
        <div class="gg-hero">
          <p class="gg-logo">GRID-GUARD</p>
          <p class="gg-sub">AMD Ryzen Edge Compute &nbsp;·&nbsp; Sector V, Kolkata</p>
          <p class="gg-tagline">
            Real-time utility anomaly detection running entirely at the edge.
            IsolationForest O(n log n) · Multi-core x86 · Zero cloud dependency.
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="gg-panel">
          <span class="gg-section-label">// Select Active Edge Modules</span>
        """, unsafe_allow_html=True)

        e_toggle = st.checkbox("⚡  Electricity Grid Monitor",
                               value=st.session_state.elect_on)
        w_toggle = st.checkbox("💧  Water Infrastructure Monitor",
                               value=st.session_state.water_on)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        disabled = not e_toggle and not w_toggle
        if disabled:
            st.warning("Select at least one module to continue.")

        if st.button("⟶  LAUNCH COMMAND CENTER", use_container_width=True,
                     disabled=disabled):
            st.session_state.elect_on = e_toggle
            st.session_state.water_on = w_toggle
            st.session_state.view = "dashboard"
            st.rerun()

        # Status footer
        st.markdown("""
        <div style="text-align:center; margin-top:40px;">
          <span class="status-dot"></span>
          <span style="font-family:'Share Tech Mono',monospace; font-size:0.7rem;
                       color:#3a6080; letter-spacing:2px;">
            EDGE NODE ONLINE &nbsp;·&nbsp; AMD RYZEN SERIES &nbsp;·&nbsp; SECTOR-V MESH ACTIVE
          </span>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ACT 2–4 — Main Dashboard
# ════════════════════════════════════════════════════════════════════════════
def render_dashboard():

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <p style="font-family:'Share Tech Mono',monospace; font-size:0.75rem;
                  letter-spacing:3px; color:#3a6080; text-transform:uppercase;
                  margin-bottom:20px;">// Edge Controls</p>
        """, unsafe_allow_html=True)

        live_stream   = st.toggle("🔴  Live Telemetry Stream", value=False)
        contamination = st.slider("Anomaly Threshold", 0.001, 0.05, 0.02,
                                  format="%.3f")

        st.markdown("<hr>", unsafe_allow_html=True)

        if st.button("← System Select", use_container_width=True):
            # Clear cached dataframes on nav back
            for key in ["electricity_df", "water_df"]:
                st.session_state.pop(key, None)
            st.session_state.view = "landing"
            st.rerun()

        st.markdown("""
        <div style="margin-top:auto; padding-top:40px;">
          <span class="status-dot"></span>
          <span style="font-family:'Share Tech Mono',monospace; font-size:0.65rem;
                       color:#2a4060; letter-spacing:1px;">
            AMD RYZEN · n_jobs=-1<br>
            O(n log n) EDGE PROC
          </span>
        </div>
        """, unsafe_allow_html=True)

    # ── Header ───────────────────────────────────────────────────────────────
    hcol1, hcol2 = st.columns([3, 1])
    hcol1.markdown(
        "<h2 style='margin:0; padding:0;'>Grid-Guard Command</h2>"
        "<p style='font-family:\"Share Tech Mono\",monospace; font-size:0.7rem; "
        "color:#3a6080; letter-spacing:2px; margin:0;'>SECTOR V · KOLKATA · EDGE NODE</p>",
        unsafe_allow_html=True,
    )
    if live_stream:
        hcol2.markdown("""
        <div style="text-align:right; padding-top:10px;">
          <span style="font-family:'Share Tech Mono',monospace; font-size:0.75rem;
                       color:#ff2d55; letter-spacing:2px;">
            ● LIVE EDGE PROCESSING
          </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Per-Utility Panel ─────────────────────────────────────────────────────
    def draw_utility(utype: str):
        is_elec = utype == "electricity"
        accent  = "#00f0ff" if is_elec else "#00c3ff"
        unit    = "kW"      if is_elec else "PSI"
        icon    = "⚡"      if is_elec else "💧"
        label   = "Electricity" if is_elec else "Water"

        # ── Data management ──────────────────────────────────────────────────
        state_key = f"{utype}_df"

        if state_key not in st.session_state or not live_stream:
            # Initial load (or reset when stream is off)
            raw = get_electricity_data(200) if is_elec else get_water_data(200)
            st.session_state[state_key] = raw
        else:
            # Append one new live point, keep rolling 200-row window
            last_t = st.session_state[state_key]["time"].iloc[-1]
            new_row = generate_live_point(utype, last_t)
            st.session_state[state_key] = (
                pd.concat([st.session_state[state_key], new_row])
                .iloc[-200:]
                .reset_index(drop=True)
            )

        # ── Detection (timed for latency metric) ────────────────────────────
        t0 = time.perf_counter()
        df = run_detection(st.session_state[state_key], contamination)
        compute_ms = (time.perf_counter() - t0) * 1000

        # ── Section header ───────────────────────────────────────────────────
        st.markdown(
            f"<h3 style='color:{accent}; margin-bottom:4px;'>"
            f"{icon} {label.upper()} GRID</h3>",
            unsafe_allow_html=True,
        )

        # ── 4 Tabs ───────────────────────────────────────────────────────────
        t_stream, t_map, t_pred, t_dispatch = st.tabs([
            "📡 Stream", "🗺️ Digital Twin", "🔮 Predictive", "📲 Dispatch"
        ])

        # ── Tab 1: Stream ────────────────────────────────────────────────────
        with t_stream:
            n_anom = int((df["anomaly"] == -1).sum())
            m1, m2 = st.columns(2)
            m1.metric("Anomalies Detected", n_anom)
            m2.metric("AMD Compute Latency", f"{compute_ms:.1f} ms")

            chart_df = pd.DataFrame({
                "Time"   : df["time"].dt.strftime("%H:%M"),
                "Normal" : df["value"].where(df["anomaly"] ==  1),
                "Anomaly": df["value"].where(df["anomaly"] == -1),
            })
            st.line_chart(
                chart_df,
                x="Time",
                y=["Normal", "Anomaly"],
                color=[accent, "#ff2d55"],
                height=220,
            )

            if n_anom:
                st.markdown(
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"font-size:0.7rem; color:#ff2d55; letter-spacing:1px;'>"
                    f"▲ {n_anom} ANOMALOUS READING(S) FLAGGED ON THIS SEGMENT</p>",
                    unsafe_allow_html=True,
                )

        # ── Tab 2: Digital Twin Map ──────────────────────────────────────────
        with t_map:
            st.markdown(
                f"<p style='font-family:\"Share Tech Mono\",monospace; "
                f"font-size:0.7rem; color:#3a6080; letter-spacing:2px;'>"
                f"SENSOR MESH · SECTOR V · "
                f"<span style='color:#ff2d55'>■</span> ANOMALY &nbsp; "
                f"<span style='color:{accent}'>■</span> NOMINAL</p>",
                unsafe_allow_html=True,
            )
            st.map(
                df,
                latitude="lat",
                longitude="lon",
                color="map_color",
                size="map_size",
                zoom=14,
            )

        # ── Tab 3: Predictive Maintenance ────────────────────────────────────
        with t_pred:
            trend = calculate_degradation_trend(df, utype)
            drift_dir = "upward load drift" if is_elec else "downward pressure drift"
            st.markdown(
                f"<p style='font-family:\"Share Tech Mono\",monospace; "
                f"font-size:0.7rem; color:#3a6080; letter-spacing:2px;'>"
                f"PREDICTIVE HEALTH SIGNAL · Rolling-20 avg + {drift_dir}</p>",
                unsafe_allow_html=True,
            )
            st.line_chart(
                pd.DataFrame({"Health Trend": trend.values}, index=df["time"]),
                color=accent,
                height=220,
            )
            current_trend = trend.iloc[-1]
            baseline_trend = trend.iloc[0]
            delta = current_trend - baseline_trend
            direction = "↑ RISING" if delta > 0 else "↓ DECLINING"
            color = "#ff2d55" if (is_elec and delta > 0) or (not is_elec and delta < 0) else "#00c87a"
            st.markdown(
                f"<p style='font-family:\"Share Tech Mono\",monospace; "
                f"font-size:0.8rem; color:{color}; letter-spacing:1px;'>"
                f"{direction} &nbsp;|&nbsp; Net drift: {delta:+.2f} {unit} over window</p>",
                unsafe_allow_html=True,
            )

        # ── Tab 4: Dispatch QR ───────────────────────────────────────────────
        with t_dispatch:
            anoms = df[df["anomaly"] == -1]

            if anoms.empty:
                st.markdown(
                    f"<div style='padding:20px; border:1px solid #0a2a1a; "
                    f"background:#071510; border-left:3px solid #00c87a; "
                    f"border-radius:2px;'>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"color:#00c87a; letter-spacing:2px; margin:0;'>"
                    f"✓ GRID NOMINAL — NO DISPATCH REQUIRED</p></div>",
                    unsafe_allow_html=True,
                )
            else:
                worst = anoms.loc[anoms["score"].idxmin()]
                payload = {
                    "system"   : "Grid-Guard AMD Edge",
                    "sector"   : "Sector V, Kolkata",
                    "utility"  : utype,
                    "value"    : round(float(worst["value"]), 4),
                    "unit"     : unit,
                    "lat"      : round(float(worst["lat"]), 6),
                    "lon"      : round(float(worst["lon"]), 6),
                    "timestamp": str(worst["time"]),
                    "priority" : "HIGH",
                }
                qr_img = make_qr_b64(payload)

                qc1, qc2 = st.columns([1, 2])
                with qc1:
                    st.markdown(
                        f"<div style='padding:8px; background:#0d1520; "
                        f"border:1px solid #1a2d3d; display:inline-block;'>"
                        f"<img src='{qr_img}' width='160' style='display:block;'/></div>"
                        f"<p style='font-family:\"Share Tech Mono\",monospace; "
                        f"font-size:0.65rem; color:#3a6080; letter-spacing:1px; "
                        f"margin-top:8px; text-align:center;'>SCAN · FIELD DISPATCH</p>",
                        unsafe_allow_html=True,
                    )
                with qc2:
                    st.error(
                        f"**⚠ OFFLINE DISPATCH READY**\n\n"
                        f"Utility  : {utype.upper()}\n"
                        f"Reading  : {worst['value']:.2f} {unit}\n"
                        f"Location : {worst['lat']:.5f}°N, {worst['lon']:.5f}°E\n"
                        f"Time     : {worst['time']}\n"
                        f"Priority : HIGH"
                    )
                    st.markdown(
                        f"<p style='font-family:\"Share Tech Mono\",monospace; "
                        f"font-size:0.7rem; color:#5a8fa8; letter-spacing:1px;'>"
                        f"QR payload contains full JSON telemetry for offline "
                        f"field-crew dispatch. No cloud connection required.</p>",
                        unsafe_allow_html=True,
                    )

    # ── Render one or both utility panels ────────────────────────────────────
    if st.session_state.elect_on and st.session_state.water_on:
        col_e, col_w = st.columns(2)
        with col_e:
            draw_utility("electricity")
        with col_w:
            draw_utility("water")
    elif st.session_state.elect_on:
        draw_utility("electricity")
    elif st.session_state.water_on:
        draw_utility("water")

    # ── Hourly Consumption Bar Chart ──────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<h3 style='margin-bottom:4px;'>📊 Hourly Consumption Overview</h3>"
        "<p style='font-family:\"Share Tech Mono\",monospace; font-size:0.7rem; "
        "color:#3a6080; letter-spacing:2px; margin-bottom:20px;'>"
        "MEAN CONSUMPTION PER HOUR OF DAY · AVERAGED ACROSS CURRENT WINDOW</p>",
        unsafe_allow_html=True,
    )

    # Build per-hour averages from whichever datasets are loaded
    all_hours = pd.DataFrame({"hour": range(24)}).set_index("hour")

    if st.session_state.elect_on and "electricity_df" in st.session_state:
        elec_df = st.session_state["electricity_df"]
        hourly_elec = (
            elec_df.groupby("hour")["value"]
            .mean()
            .rename("⚡ Electricity (kW)")
        )
        all_hours = all_hours.join(hourly_elec)

    if st.session_state.water_on and "water_df" in st.session_state:
        water_df = st.session_state["water_df"]
        hourly_water = (
            water_df.groupby("hour")["value"]
            .mean()
            .rename("💧 Water (PSI)")
        )
        all_hours = all_hours.join(hourly_water)

    all_hours = all_hours.reset_index()
    all_hours["Hour"] = all_hours["hour"].apply(lambda h: f"{h:02d}:00")
    all_hours = all_hours.drop(columns="hour").set_index("Hour")

    # Color list: cyan for electricity, blue for water (matching theme)
    bar_colors = []
    if st.session_state.elect_on and "⚡ Electricity (kW)" in all_hours.columns:
        bar_colors.append("#00f0ff")
    if st.session_state.water_on and "💧 Water (PSI)" in all_hours.columns:
        bar_colors.append("#00c3ff")

    if not all_hours.empty and len(all_hours.columns) > 0:
        # Side-by-side bar chart
        bc1, bc2 = st.columns([5, 1])
        with bc1:
            st.bar_chart(
                all_hours,
                color=bar_colors if bar_colors else None,
                height=300,
            )
        with bc2:
            # Peak hour callouts
            st.markdown(
                "<span style='font-family:\"Share Tech Mono\",monospace; "
                "font-size:0.65rem; color:#3a6080; letter-spacing:2px;'>"
                "PEAK HOURS</span>",
                unsafe_allow_html=True,
            )
            if "⚡ Electricity (kW)" in all_hours.columns:
                peak_e = all_hours["⚡ Electricity (kW)"].idxmax()
                val_e  = all_hours["⚡ Electricity (kW)"].max()
                st.markdown(
                    f"<div style='background:#0d1520; border:1px solid #1a2d3d; "
                    f"border-left:3px solid #00f0ff; border-radius:2px; "
                    f"padding:10px 12px; margin-bottom:10px;'>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"font-size:0.65rem; color:#5a8fa8; margin:0; letter-spacing:1px;'>"
                    f"⚡ ELEC PEAK</p>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"color:#00f0ff; font-size:1.1rem; margin:4px 0 0;'>{peak_e}</p>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"color:#3a6080; font-size:0.7rem; margin:2px 0 0;'>{val_e:.1f} kW</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            if "💧 Water (PSI)" in all_hours.columns:
                peak_w = all_hours["💧 Water (PSI)"].idxmax()
                val_w  = all_hours["💧 Water (PSI)"].max()
                st.markdown(
                    f"<div style='background:#0d1520; border:1px solid #1a2d3d; "
                    f"border-left:3px solid #00c3ff; border-radius:2px; "
                    f"padding:10px 12px; margin-bottom:10px;'>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"font-size:0.65rem; color:#5a8fa8; margin:0; letter-spacing:1px;'>"
                    f"💧 WATER PEAK</p>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"color:#00c3ff; font-size:1.1rem; margin:4px 0 0;'>{peak_w}</p>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"color:#3a6080; font-size:0.7rem; margin:2px 0 0;'>{val_w:.1f} PSI</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            # Off-peak callout
            if "⚡ Electricity (kW)" in all_hours.columns:
                offpeak_e = all_hours["⚡ Electricity (kW)"].idxmin()
                st.markdown(
                    f"<div style='background:#0d1520; border:1px solid #1a2d3d; "
                    f"border-left:3px solid #1a2d3d; border-radius:2px; "
                    f"padding:10px 12px;'>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"font-size:0.65rem; color:#3a6080; margin:0; letter-spacing:1px;'>"
                    f"⚡ OFF-PEAK</p>"
                    f"<p style='font-family:\"Share Tech Mono\",monospace; "
                    f"color:#3a6080; font-size:1.1rem; margin:4px 0 0;'>{offpeak_e}</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("No data loaded yet. Launch the dashboard and data will appear here.")

    # ── Live Loop ─────────────────────────────────────────────────────────────
    if live_stream:
        time.sleep(1.5)
        st.rerun()


# ── Router ───────────────────────────────────────────────────────────────────
if st.session_state.view == "landing":
    render_landing()
else:
    render_dashboard()
