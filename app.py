"""CCS2 150 kW solar-assisted charger and microgrid simulator.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.ems_v2g_controller import (
    CCCVCharger,
    CCCVSpec,
    EMSConfig,
    EnergyManagementSystem,
    clear_sky_irradiance,
    grid_frequency,
)
from src.battery_model import BatteryPack, EV_800V
from src.power_converters import ActiveFrontEnd, DualActiveBridge

# --------------------------------------------------------------------------
# Palette shared with scripts/generate_diagrams.py
# --------------------------------------------------------------------------
BG = "#0B1220"
PANEL = "#111C2E"
GRID_LINE = "#22314A"
TEXT = "#E6EDF7"
MUTED = "#8AA0BD"
CYAN = "#38BDF8"
AMBER = "#FBBF24"
GREEN = "#34D399"
RED = "#F87171"
VIOLET = "#A78BFA"

st.set_page_config(page_title="150 kW CCS2 EVSE + V2G Microgrid",
                   page_icon="⚡", layout="wide")

st.markdown(
    f"""
    <style>
      .stApp {{ background: {BG}; color: {TEXT}; }}
      section[data-testid="stSidebar"] {{ background: {PANEL}; }}
      .block-container {{ padding-top: 2.2rem; }}
      h1, h2, h3 {{ color: {TEXT}; letter-spacing: -0.01em; }}
      .kpi {{
        background: {PANEL}; border: 1px solid {GRID_LINE}; border-radius: 10px;
        padding: 14px 18px; height: 100%;
      }}
      .kpi .label {{ color: {MUTED}; font-size: 0.78rem; text-transform: uppercase;
                     letter-spacing: 0.08em; }}
      .kpi .value {{ color: {TEXT}; font-size: 1.75rem; font-weight: 600;
                     font-variant-numeric: tabular-nums; }}
      .kpi .unit {{ color: {MUTED}; font-size: 0.95rem; margin-left: 4px; }}
      div[data-testid="stMetricValue"] {{ color: {TEXT}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_STYLE = {
    "figure.facecolor": PANEL,
    "axes.facecolor": PANEL,
    "savefig.facecolor": PANEL,
    "axes.edgecolor": GRID_LINE,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID_LINE,
    "grid.alpha": 0.7,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
}


# --------------------------------------------------------------------------
# Cached models
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_day(irradiance_scale: float, peak_tariff: float, ev_soc: float, v2g_mode: str) -> pd.DataFrame:
    cfg = EMSConfig(v2g_mode=v2g_mode, ev_initial_soc=ev_soc, dt_s=30.0)
    ems = EnergyManagementSystem(cfg)
    return ems.simulate_day(
        irradiance_scale=irradiance_scale,
        peak_tariff_eur_kwh=peak_tariff,
        ev_initial_soc=ev_soc,
        v2g_mode=v2g_mode,
    )


@st.cache_data(show_spinner=False)
def run_bus(load_kw: float) -> dict[str, np.ndarray]:
    afe = ActiveFrontEnd()

    def profile(t: float) -> float:
        if t < 0.15:
            return 20.0
        if t < 0.40:
            return load_kw
        if t < 0.55:
            return 0.35 * load_kw
        return 0.8 * load_kw

    return afe.simulate_bus(profile, duration_s=0.6, dt_s=20e-6)


@st.cache_data(show_spinner=False)
def run_charge_curves(soc0: float) -> pd.DataFrame:
    pack = BatteryPack(EV_800V, soc=soc0)
    charger = CCCVCharger(CCCVSpec(target_soc=0.90))
    rows = []
    t = 0.0
    dt = 1.0
    while t < 5400:
        current, phase = charger.command(pack)
        if phase == "COMPLETE":
            break
        pack.step(current, dt)
        rows.append(
            {
                "t_min": t / 60.0,
                "voltage_v": pack.terminal_voltage(current),
                "current_a": current,
                "soc_pct": 100 * pack.soc,
                "power_kw": pack.terminal_voltage(current) * current / 1e3,
                "phase": phase,
            }
        )
        t += dt
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Operating point")
    irradiance = st.slider("Solar irradiance (W/m²)", 0, 1100, 820, 10)
    peak_tariff = st.slider("Grid peak tariff (€/kWh)", 0.15, 0.60, 0.32, 0.01)
    ev_soc = st.slider("EV initial SoC (%)", 5, 95, 22, 1)
    v2g_mode = st.selectbox("V2G mode", ["bidirectional", "unidirectional", "off"], index=0)
    hour = st.slider("Time of day (h)", 0.0, 23.9, 18.5, 0.5)
    st.caption(
        "Irradiance scales the clear-sky profile; the peak tariff sets the 17:00-21:00 "
        "energy price; V2G mode enables/disables the EV discharge leg."
    )

df = run_day(irradiance / 820.0, peak_tariff, ev_soc / 100.0, v2g_mode)
row = df.iloc[int(np.argmin(np.abs(df["hour"] - hour)))]
bus_preview = run_bus(max(20.0, float(df["ev_kw"].clip(lower=0).max())))

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("150 kW CCS2 solar-assisted EV charger")
st.caption(
    "AFE 400 V → 800 V DC link · 200 kWp PV MPPT · 250 kWh BESS · 150 kW DAB · "
    "V2G droop · OCPP 2.0.1 / ISO 15118-2"
)

c1, c2, c3, c4, c5 = st.columns(5)
kpis = [
    (c1, "DC bus", "800.0", "V", f"{bus_preview['v_dc'].min():.0f}–{bus_preview['v_dc'].max():.0f} V under load steps"),
    (c2, "EV power", f"{row['ev_kw']:+.0f}", "kW", row["ev_phase"].replace('_', ' ')),
    (c3, "Grid exchange", f"{row['grid_kw']:+.0f}", "kW", "import" if row["grid_kw"] >= 0 else "export"),
    (c4, "Tariff", f"{row['price_eur_kwh']:.3f}", "€/kWh", f"grid {row['freq_hz']:.3f} Hz"),
    (c5, "EV SoC", f"{100 * row['ev_soc']:.0f}", "%", f"BESS {100 * row['bess_soc']:.0f} %"),
]
for col, label, value, unit, sub in kpis:
    col.markdown(
        f"<div class='kpi'><div class='label'>{label}</div>"
        f"<div class='value'>{value}<span class='unit'>{unit}</span></div>"
        f"<div class='label'>{sub}</div></div>",
        unsafe_allow_html=True,
    )

st.write("")

# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
import copy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(copy.deepcopy(PLOT_STYLE))


def styled(fig):
    for ax in fig.axes:
        ax.grid(True, alpha=0.55, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    return fig


tab_bus, tab_chg, tab_grid = st.tabs(
    ["DC bus stability", "CC/CV charging", "24 h grid exchange"]
)

with tab_bus:
    bus = run_bus(max(20.0, float(df["ev_kw"].clip(lower=0).max())))
    fig, ax = plt.subplots(figsize=(9, 3.1), dpi=140)
    ax.plot(bus["t"] * 1e3, bus["v_dc"], color=CYAN, lw=1.1)
    ax.axhline(800.0, color=MUTED, ls="--", lw=0.8)
    ax.set_ylim(780, 820)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("800 V DC link (V)")
    ax.set_title("Active front end bus regulation under 150 kW load steps")
    ax2 = ax.twinx()
    ax2.step(bus["t"] * 1e3, bus["p_load_kw"], color=AMBER, lw=0.9, alpha=0.75, where="post")
    ax2.set_ylabel("load (kW)", color=AMBER)
    ax2.tick_params(colors=AMBER)
    ax2.spines["top"].set_visible(False)
    st.pyplot(styled(fig), clear_figure=True)
    st.caption(
        f"PI DC-link regulator, 3 mF bus, 400 µs power-loop lag. "
        f"Min {bus['v_dc'].min():.1f} V, max {bus['v_dc'].max():.1f} V."
    )

with tab_chg:
    chg = run_charge_curves(ev_soc / 100.0)
    if chg.empty:
        st.info("Pack is already at target SoC.")
    else:
        fig, (ax_v, ax_i, ax_s) = plt.subplots(3, 1, figsize=(9, 6.2), dpi=140, sharex=True)
        ax_v.plot(chg["t_min"], chg["voltage_v"], color=AMBER)
        ax_v.set_ylabel("pack voltage (V)")
        ax_i.plot(chg["t_min"], chg["current_a"], color=CYAN)
        ax_i.set_ylabel("current (A)")
        knee = chg[chg["phase"] == "CV"]
        if not knee.empty:
            t_knee = knee["t_min"].iloc[0]
            soc_knee = knee["soc_pct"].iloc[0]
            for a in (ax_v, ax_i):
                a.axvline(t_knee, color=GREEN, ls="--", lw=0.9)
            ax_i.annotate(f"CC→CV at {soc_knee:.0f} % SoC", (t_knee, knee["current_a"].iloc[0]),
                          xytext=(12, -28), textcoords="offset points", color=GREEN, fontsize=9)
        ax_s.plot(chg["t_min"], chg["soc_pct"], color=GREEN)
        ax_s.axhline(80, color=MUTED, ls=":", lw=0.8)
        ax_s.set_ylabel("SoC (%)")
        ax_s.set_xlabel("session time (min)")
        for a in (ax_v, ax_i, ax_s):
            a.grid(True, alpha=0.5, lw=0.6)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
        fig.suptitle(f"CC/CV session from {ev_soc} % SoC · {chg['power_kw'].max():.0f} kW peak",
                     color=TEXT, fontsize=10.5)
        st.pyplot(fig, clear_figure=True)

with tab_grid:
    fig, (ax_g, ax_p, ax_f) = plt.subplots(3, 1, figsize=(9, 6.4), dpi=140, sharex=True)
    ax_g.plot(df["hour"], df["grid_kw"], color=CYAN, lw=1.2, label="grid")
    ax_g.plot(df["hour"], df["pv_kw"], color=AMBER, lw=1.0, alpha=0.85, label="PV")
    ax_g.plot(df["hour"], df["ev_kw"], color=VIOLET, lw=0.9, alpha=0.9, label="EV (+charge / −V2G)")
    ax_g.axhline(220, color=RED, ls="--", lw=0.8)
    ax_g.fill_between(df["hour"], df["grid_kw"], 0, where=df["grid_kw"] < 0, color=CYAN, alpha=0.18)
    ax_g.set_ylabel("power (kW)")
    ax_g.legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    ax_p.plot(df["hour"], df["price_eur_kwh"], color=GREEN)
    ax_p.set_ylabel("€/kWh")
    ax_f.plot(df["hour"], df["freq_hz"], color=RED, lw=0.9)
    ax_f.axhline(49.99, color=MUTED, ls=":", lw=0.7)
    ax_f.set_ylabel("Hz")
    ax_f.set_xlabel("hour of day")
    for a in (ax_g, ax_p, ax_f):
        a.axvline(hour, color=TEXT, ls="--", lw=0.7, alpha=0.6)
        a.grid(True, alpha=0.5, lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    st.pyplot(fig, clear_figure=True)
    st.caption(
        f"Day totals: import {df['grid_kw'].clip(lower=0).sum() * df['dt_h'].iloc[0]:.0f} kWh, "
        f"export {-df['grid_kw'].clip(upper=0).sum() * df['dt_h'].iloc[0]:.0f} kWh, "
        f"PV {df['pv_kwh'].sum():.0f} kWh, EV {df['ev_kw'].clip(lower=0).sum() * df['dt_h'].iloc[0]:.0f} kWh, "
        f"V2G {-df['ev_kw'].clip(upper=0).sum() * df['dt_h'].iloc[0]:.0f} kWh."
    )

# --------------------------------------------------------------------------
# Converter operating point table
# --------------------------------------------------------------------------
st.subheader("Converter operating point")
dab = DualActiveBridge()
p_ev = max(float(row["ev_kw"]), 0.0) or 150.0
v_ev = float(row["ev_voltage_v"])
op = dab.operating_point(p_ev, v_ev)
st.dataframe(
    pd.DataFrame(
        [
            ["AFE efficiency", f"{100 * ActiveFrontEnd().efficiency(p_ev):.2f} %", "400/√3 V phase, 8 kHz"],
            ["DAB phase shift", f"{op['shift']:+.3f}", "SPS, 20 kHz, 20 µH"],
            ["DAB efficiency", f"{100 * op['efficiency']:.2f} %", "incl. voltage-ratio penalty"],
            ["DAB primary RMS", f"{op['i_pri_rms_a']:.0f} A", "transformer, 800 V side"],
            ["ZVS margin", f"{op['zvs_margin']:+.2f}", "> 0 = soft switching"],
            ["EV pack", f"{v_ev:.0f} V", f"{row['ev_phase']}"],
        ],
        columns=["Quantity", "Value", "Basis"],
    ),
    hide_index=True,
    width="stretch",
)

st.caption(
    "Models are design-study grade (averaged converters, lumped battery). "
    "Figures are generated by scripts/generate_diagrams.py."
)
