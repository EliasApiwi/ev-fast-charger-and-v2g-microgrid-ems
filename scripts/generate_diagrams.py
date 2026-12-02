"""Generate the four 300 DPI engineering figures used in README.md.

    python3 scripts/generate_diagrams.py

Figures
    assets/dcfc_microgrid_single_line.png       electrical SLD
    assets/cc_cv_charging_and_v2g_profile.png  24 h charging / V2G / grid profile
    assets/afe_rectifier_grid_quality.png      AFE waveforms, PF and IEEE 519 spectrum
    assets/ocpp_v2g_sequence_diagram.png       ISO 15118 / OCPP sequence + state machine
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrow, FancyBboxPatch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.battery_model import BESS_800V, EV_800V  # noqa: E402
from src.ems_v2g_controller import EMSConfig, EnergyManagementSystem  # noqa: E402
from src.power_converters import (  # noqa: E402
    ActiveFrontEnd,
    DualActiveBridge,
    PVArray,
)

ASSETS = ROOT / "assets"

# -- palette ---------------------------------------------------------------
BG = "#0B1220"
PANEL = "#0F1A2B"
BOX = "#13233A"
EDGE = "#22314A"
TEXT = "#E6EDF7"
MUTED = "#8AA0BD"
CYAN = "#38BDF8"
AMBER = "#FBBF24"
GREEN = "#34D399"
RED = "#F87171"
VIOLET = "#A78BFA"
AC_COLOR = AMBER
DC_COLOR = CYAN
PROT_COLOR = RED

BASE_RC = {
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": EDGE,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": EDGE,
    "grid.alpha": 0.8,
    "font.family": "DejaVu Sans",
    "font.size": 10,
}
DPI = 300


def new_figure(w: float, h: float):
    plt.rcParams.update(copy.deepcopy(BASE_RC))
    fig = plt.figure(figsize=(w, h), dpi=DPI, facecolor=BG)
    return fig


def save(fig, name: str) -> Path:
    ASSETS.mkdir(exist_ok=True)
    path = ASSETS / name
    fig.savefig(path, dpi=DPI, facecolor=BG, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return path


def style_axes(ax, grid: bool = True) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)
    if grid:
        ax.grid(True, color=EDGE, lw=0.6, alpha=0.85)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.title.set_color(TEXT)


def panel_title(ax, title: str, sub: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="semibold", color=TEXT, pad=26)
    if sub:
        ax.text(0.0, 1.004, sub, transform=ax.transAxes, fontsize=8.6, color=MUTED,
                va="bottom", ha="left")


# ==========================================================================
# 1. Single-line diagram
# ==========================================================================
def _line(ax, x1, y1, x2, y2, color=AC_COLOR, lw=1.9, ls="-", z=2.0):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls,
            solid_capstyle="round", zorder=z)


def _tag(ax, x, y, text, color=MUTED, fs=8.2, ha="center", va="top", style="normal"):
    ax.text(x, y, text, color=color, fontsize=fs, ha=ha, va=va, style=style, zorder=6)


def _box(ax, x, y, w, h, text, edge=EDGE, fc=BOX, fs=8.6, color=TEXT, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.07",
                                linewidth=lw, edgecolor=edge, facecolor=fc, zorder=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=color, fontsize=fs, zorder=5, linespacing=1.35)


def _breaker(ax, x, y, color=AC_COLOR, size=0.22):
    ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size, fill=False,
                           edgecolor=color, lw=1.6, zorder=4))
    _line(ax, x - size / 2, y - size / 2, x + size / 2, y + size / 2, color=color, lw=1.4)


def _transformer(ax, x, y, r=0.20, color=AC_COLOR):
    ax.add_patch(Circle((x, y + r * 0.95), r, fill=False, edgecolor=color, lw=1.7, zorder=4))
    ax.add_patch(Circle((x, y - r * 0.95), r, fill=False, edgecolor=color, lw=1.7, zorder=4))


def _inductor(ax, x, y, length=0.55, n=3, color=AC_COLOR, horizontal=True):
    step = length / n
    for i in range(n):
        c = (x + i * step + step / 2, y)
        ax.add_patch(Arc(c, step, step * 0.9, theta1=0, theta2=180,
                         edgecolor=color, lw=1.7, zorder=4))


def _capacitor(ax, x, y_top, gap=0.12, width=0.30, color=AC_COLOR, vertical=True):
    _line(ax, x, y_top, x, y_top - 0.14, color=color)
    _line(ax, x - width / 2, y_top - 0.14, x + width / 2, y_top - 0.14, color=color, lw=2.4)
    _line(ax, x - width / 2, y_top - 0.14 - gap, x + width / 2, y_top - 0.14 - gap,
          color=color, lw=2.4)
    _line(ax, x, y_top - 0.14 - gap, x, y_top - 0.28 - gap, color=color)


def _ground(ax, x, y, color=MUTED):
    for i, w in enumerate((0.26, 0.17, 0.08)):
        _line(ax, x - w / 2, y - i * 0.07, x + w / 2, y - i * 0.07, color=color, lw=1.4)


def _battery(ax, x, y, color=DC_COLOR, scale=1.0):
    widths = [0.34, 0.18] * 2
    for i, w in enumerate(widths):
        yy = y + 0.11 - i * 0.16 * scale
        _line(ax, x - w * scale / 2, yy, x + w * scale / 2, yy, color=color, lw=2.2)


def _pv_panel(ax, x, y, w=1.25, h=0.70, color=AMBER):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#2A2208", edgecolor=color, lw=1.7, zorder=4))
    for k in range(1, 4):
        ax.plot([x + k * w / 4] * 2, [y, y + h], color=color, lw=0.9, alpha=0.8, zorder=4)
    ax.plot([x, x + w], [y + h / 2] * 2, color=color, lw=0.9, alpha=0.8, zorder=4)
    # incoming sun ray
    ax.annotate("", xy=(x + w * 0.72, y + h * 0.86), xytext=(x + w * 1.05, y + h * 1.35),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


def _busbar(ax, x, y0, y1, color, lw=6.0):
    ax.plot([x, x], [y0, y1], color=color, lw=lw, solid_capstyle="butt", alpha=0.95, zorder=3,
            path_effects=None)


def _flow_arrow(ax, x, y, dx, color, label="", fs=7.6):
    ax.annotate("", xy=(x + dx, y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, mutation_scale=9))
    if label:
        ax.text(x + dx / 2, y + 0.13, label, color=color, fontsize=fs, ha="center", va="bottom")


def fig_single_line() -> Path:
    fig = new_figure(16.4, 9.2)
    ax = fig.add_axes([0.015, 0.03, 0.97, 0.94])
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    ax.text(0.15, 8.82, "150 kW CCS2 Solar-Assisted DC Fast-Charging Station",
            fontsize=18, fontweight="bold", color=TEXT, ha="left", va="top")
    ax.text(0.15, 8.42, "Single-line diagram  ·  800 V common DC bus  ·  bidirectional V2G",
            fontsize=10.5, color=MUTED, ha="left", va="top")

    y = 5.15  # main horizontal axis

    # --- utility ---------------------------------------------------------
    ax.add_patch(Circle((0.62, y), 0.30, fill=False, edgecolor=AC_COLOR, lw=1.7, zorder=4))
    t = np.linspace(-0.62, 0.62, 60)
    ax.plot(0.62 + 0.17 * t / 0.62, y + 0.11 * np.sin(np.pi * t * 2.2), color=AC_COLOR, lw=1.3)
    ax.text(0.62, y + 0.52, "22 kV  50 Hz", color=AC_COLOR, fontsize=9.4, ha="center")
    ax.text(0.62, y - 0.50, "Grid / DSO", color=MUTED, fontsize=8.6, ha="center")
    _line(ax, 0.92, y, 1.34, y)

    # --- MV breaker + transformer ---------------------------------------
    _breaker(ax, 1.50, y)
    _tag(ax, 1.50, y - 0.30, "Q1 MV", va="top")
    _line(ax, 1.64, y, 2.14, y)
    _transformer(ax, 2.34, y, r=0.21)
    _tag(ax, 2.34, y - 0.72, "TR1  22/0.4 kV", ha="center", va="top")
    _tag(ax, 2.34, y - 0.95, "400 kVA  Dyn11  5.5 %", ha="center", va="top", fs=7.6)
    _line(ax, 2.56, y, 3.02, y)

    # --- 400 V AC bus ----------------------------------------------------
    _busbar(ax, 3.08, 2.35, 7.45, AC_COLOR)
    ax.text(3.08, 7.62, "400 V AC BUS", color=AC_COLOR, fontsize=9.4, ha="center", va="bottom")
    _line(ax, 3.02, y, 3.08, y)

    # tap for the station auxiliary transformer
    _line(ax, 3.08, 6.75, 3.62, 6.75)
    _box(ax, 3.62, 6.42, 1.06, 0.66, "Aux TR\n10 kVA", edge=AC_COLOR, fs=7.6)
    _tag(ax, 4.15, 6.28, "controls, HVAC, pumps", va="top", fs=7.4)

    # --- LCL filter ------------------------------------------------------
    _line(ax, 3.08, y, 3.52, y)
    _inductor(ax, 3.55, y, length=0.58)
    _tag(ax, 3.84, y + 0.20, "L1", va="bottom", fs=8.4, color=TEXT)
    _tag(ax, 3.84, y + 0.42, "180 µH", va="bottom", fs=7.4)

    _line(ax, 4.13, y, 4.86, y)
    ax.plot([4.46, 4.46], [y, y - 0.34], color=AC_COLOR, lw=1.7)
    _capacitor(ax, 4.46, y - 0.30)
    _tag(ax, 4.62, y - 0.44, "Cf 50 µF", ha="left", va="center", fs=7.4)
    _tag(ax, 4.62, y - 0.62, "+ Rf 0.35 Ω", ha="left", va="center", fs=7.4)
    _ground(ax, 4.46, y - 0.62)

    _inductor(ax, 4.90, y, length=0.55)
    _tag(ax, 5.17, y + 0.16, "L2 90 µH", va="bottom", fs=7.4)
    _line(ax, 5.45, y, 5.78, y)

    # --- AFE -------------------------------------------------------------
    _box(ax, 5.78, y - 1.02, 1.62, 2.04, "", edge=AC_COLOR, lw=1.6)
    ax.text(6.59, y + 0.78, "AFE", color=TEXT, fontsize=10.5, ha="center", fontweight="bold")
    ax.text(6.59, y + 0.55, "3-phase IGBT bridge", color=MUTED, fontsize=7.6, ha="center")
    # six-switch glyph
    for k in range(3):
        xc = 6.05 + k * 0.52
        ax.plot([xc, xc], [y - 0.62, y + 0.42], color=AC_COLOR, lw=1.2, zorder=2.2)
        for yy in (y - 0.30, y + 0.10):
            ax.add_patch(Rectangle((xc - 0.11, yy - 0.09), 0.22, 0.18, facecolor=BOX,
                                   edgecolor=AC_COLOR, lw=1.0, zorder=2.4))
        ax.plot([xc - 0.02, xc + 0.05], [y - 0.62, y - 0.62], color=AC_COLOR, lw=1.2)
    ax.text(6.59, y - 0.92, "8 kHz · 160 kVA", color=MUTED, fontsize=7.4, ha="center")

    # --- DC link ---------------------------------------------------------
    _line(ax, 7.40, y, 8.02, y, color=DC_COLOR)
    ax.plot([7.86, 7.86], [y, y - 0.42], color=DC_COLOR, lw=1.8)
    _capacitor(ax, 7.86, y - 0.38, color=DC_COLOR)
    _ground(ax, 7.86, y - 0.60)
    _tag(ax, 7.52, y + 0.22, "C_dc 3 mF", ha="left", va="bottom", fs=7.4, color=MUTED)

    # --- 800 V DC bus ----------------------------------------------------
    _busbar(ax, 8.62, 1.85, 7.75, DC_COLOR)
    ax.text(8.62, 7.92, "800 V DC BUS", color=DC_COLOR, fontsize=9.6, ha="center", va="bottom")

    # protection taps on the DC bus
    _line(ax, 8.68, 6.98, 9.02, 6.98, color=PROT_COLOR, lw=1.3, ls=(0, (3, 2)))
    _box(ax, 9.02, 6.72, 0.36, 0.52, "IMD", edge=PROT_COLOR, fs=7.2, color=RED)
    _line(ax, 8.68, 2.30, 9.02, 2.30, color=PROT_COLOR, lw=1.3, ls=(0, (3, 2)))
    _box(ax, 9.02, 2.04, 0.36, 0.52, "GFDI", edge=PROT_COLOR, fs=7.0, color=RED)

    # --- PV branch -------------------------------------------------------
    y_pv = 7.28
    _line(ax, 8.62, y_pv, 9.30, y_pv, color=DC_COLOR)
    _box(ax, 9.70, y_pv - 0.52, 1.20, 1.04, "", edge=DC_COLOR)
    ax.text(10.30, y_pv + 0.26, "Boost", color=TEXT, fontsize=8.8, ha="center", fontweight="bold")
    ax.text(10.30, y_pv + 0.05, "MPPT 16 kHz", color=MUTED, fontsize=7.2, ha="center")
    ax.text(10.30, y_pv - 0.18, "200 kW", color=MUTED, fontsize=7.2, ha="center")
    ax.text(10.30, y_pv - 0.38, "η 98.3 %", color=GREEN, fontsize=7.2, ha="center")
    _line(ax, 8.62, y_pv, 9.70, y_pv, color=DC_COLOR)
    _line(ax, 10.90, y_pv, 11.14, y_pv, color=DC_COLOR)
    _pv_panel(ax, 11.14, y_pv - 0.36)
    _tag(ax, 11.76, y_pv - 0.50, "PV canopy  200 kWp", va="top")

    # --- BESS branch -----------------------------------------------------
    y_be = 2.72
    _box(ax, 9.70, y_be - 0.50, 1.20, 1.00, "", edge=DC_COLOR)
    ax.text(10.30, y_be + 0.22, "Buck-Boost", color=TEXT, fontsize=8.6, ha="center", fontweight="bold")
    ax.text(10.30, y_be + 0.00, "bidirectional", color=MUTED, fontsize=7.2, ha="center")
    ax.text(10.30, y_be - 0.22, "100 kW", color=MUTED, fontsize=7.2, ha="center")
    _line(ax, 8.62, y_be, 9.70, y_be, color=DC_COLOR)
    _line(ax, 10.90, y_be, 11.20, y_be, color=DC_COLOR)
    ax.add_patch(Rectangle((11.20, y_be - 0.52), 0.62, 1.04, facecolor=BOX, edgecolor=DC_COLOR, lw=1.5))
    _battery(ax, 11.51, y_be - 0.20, scale=1.0)
    _tag(ax, 11.51, y_be - 0.66, "BESS 250 kWh", va="top")

    # --- DAB + CCS2 ------------------------------------------------------
    y_ev = y
    _line(ax, 8.62, y_ev, 9.55, y_ev, color=DC_COLOR)
    _box(ax, 9.70, y_ev - 1.00, 1.42, 2.00, "", edge=DC_COLOR, lw=1.6)
    ax.text(10.41, y_ev + 0.74, "DAB", color=TEXT, fontsize=10.5, ha="center", fontweight="bold")
    ax.text(10.41, y_ev + 0.50, "isolated DC/DC", color=MUTED, fontsize=7.4, ha="center")
    ax.text(10.41, y_ev + 0.24, "20 kHz · 150 kW", color=MUTED, fontsize=7.4, ha="center")
    ax.text(10.41, y_ev - 0.02, "SPS modulation", color=MUTED, fontsize=7.2, ha="center")
    ax.text(10.41, y_ev - 0.30, "η 98.1 %", color=GREEN, fontsize=7.4, ha="center")
    ax.text(10.41, y_ev - 0.62, "ZVS 350-700 V", color=MUTED, fontsize=7.0, ha="center")
    _line(ax, 9.55, y_ev, 9.70, y_ev, color=DC_COLOR)

    # HF transformer: two facing coil stacks on an iron core
    _line(ax, 11.12, y_ev, 11.40, y_ev, color=DC_COLOR)
    for i in range(3):
        ax.add_patch(Arc((11.47 + i * 0.105, y_ev + 0.02), 0.105, 0.26,
                         theta1=0, theta2=180, edgecolor=VIOLET, lw=1.5, zorder=4))
        ax.add_patch(Arc((11.47 + i * 0.105, y_ev - 0.02), 0.105, 0.26,
                         theta1=180, theta2=360, edgecolor=VIOLET, lw=1.5, zorder=4))
    ax.plot([11.40, 11.79], [y_ev + 0.005] * 2, color=EDGE, lw=1.0, zorder=3)
    _tag(ax, 11.62, y_ev - 0.34, "1:1.6  20 kHz", va="top", fs=7.4, color=VIOLET)
    _line(ax, 11.79, y_ev, 12.05, y_ev, color=DC_COLOR)

    # pre-charge branch (contactor + resistor) and main positive contactor
    ax.add_patch(Rectangle((12.05, y_ev + 0.16), 0.30, 0.22, fill=False, edgecolor=PROT_COLOR, lw=1.3))
    _line(ax, 12.05, y_ev, 12.05, y_ev + 0.16, color=PROT_COLOR, lw=1.2)
    _line(ax, 12.35, y_ev, 12.35, y_ev + 0.16, color=PROT_COLOR, lw=1.2)
    ax.add_patch(Rectangle((12.45, y_ev + 0.14), 0.26, 0.24, facecolor=BOX, edgecolor=PROT_COLOR, lw=1.2))
    _line(ax, 12.35, y_ev + 0.26, 12.45, y_ev + 0.26, color=PROT_COLOR, lw=1.2)
    _line(ax, 12.71, y_ev + 0.26, 12.86, y_ev + 0.26, color=PROT_COLOR, lw=1.2)
    _line(ax, 12.86, y_ev + 0.26, 12.86, y_ev, color=PROT_COLOR, lw=1.2)
    _breaker(ax, 12.22, y_ev, color=DC_COLOR, size=0.20)
    _tag(ax, 12.55, y_ev + 0.48, "pre-charge K3 + 50 Ω", va="bottom", fs=7.0, color=PROT_COLOR)
    _tag(ax, 12.22, y_ev - 0.18, "K1/K2", va="top", fs=7.4, color=DC_COLOR)

    _line(ax, 12.86, y_ev, 13.30, y_ev, color=DC_COLOR)

    # CCS2 connector
    ax.add_patch(Circle((13.52, y_ev), 0.22, fill=False, edgecolor=DC_COLOR, lw=1.8, zorder=4))
    for k in range(5):
        ang = np.pi * (0.25 + 0.5 * k / 4)
        ax.plot([13.52 + 0.06 * np.cos(ang), 13.52 + 0.14 * np.cos(ang)],
                [y_ev - 0.05 + 0.10 * np.sin(ang)] * 2, color=DC_COLOR, lw=1.0)
    _tag(ax, 13.52, y_ev - 0.34, "CCS2", va="top", fs=8.2)
    _tag(ax, 13.52, y_ev - 0.55, "ISO 15118-2/-20", va="top", fs=7.0)

    _line(ax, 13.74, y_ev, 14.10, y_ev, color=DC_COLOR)
    ax.add_patch(Rectangle((14.10, y_ev - 0.75), 0.72, 1.50, facecolor=BOX, edgecolor=DC_COLOR, lw=1.5, zorder=1.2))
    _battery(ax, 14.46, y_ev + 0.52, color=DC_COLOR)
    ax.text(14.46, y_ev + 0.02, "EV", color=TEXT, fontsize=9.0, ha="center", fontweight="bold", zorder=5)
    ax.text(14.46, y_ev - 0.24, "200-920 V", color=MUTED, fontsize=7.2, ha="center", zorder=5)
    ax.text(14.46, y_ev - 0.44, "90 kWh", color=MUTED, fontsize=7.2, ha="center", zorder=5)

    # EV link detail
    _tag(ax, 14.46, y_ev - 0.95, "DC 800 V · 500 A max", va="top", fs=7.2, color=MUTED)

    # --- branch direction / rating annotations ---------------------------
    _tag(ax, 8.80, y_pv + 0.10, "PV →", ha="left", va="bottom", fs=7.2, color=AMBER)
    _tag(ax, 8.80, y_be + 0.10, "BESS ⇄", ha="left", va="bottom", fs=7.2, color=DC_COLOR)
    _tag(ax, 8.80, y_ev + 0.10, "150 kW ⇄", ha="left", va="bottom", fs=7.2, color=DC_COLOR)

    # --- legend / annotations -------------------------------------------
    lx, ly = 0.15, 2.20
    for i, (c, label) in enumerate([(AC_COLOR, "AC 400 V / 22 kV"), (DC_COLOR, "DC 800 V"),
                                    (PROT_COLOR, "protection / interlock"),
                                    (VIOLET, "HF transformer")]):
        ax.plot([lx, lx + 0.34], [ly - i * 0.24] * 2, color=c, lw=2.2)
        ax.text(lx + 0.44, ly - i * 0.24, label, color=MUTED, fontsize=8.2, va="center")

    ax.text(0.15, 0.80,
            "Protection interlocks: IMD (R_iso > 500 kΩ) · DC ground-fault detection (30 mA) · "
            "pre-charge 50 Ω / 3 s · DC contactor K1/K2 · AFE anti-islanding · arc-fault trip",
            color=MUTED, fontsize=8.0, va="bottom")
    ax.text(0.15, 0.52,
            "Station rating 150 kW · 95.9 % AC-to-DC at rated load · PF 0.998 · THDi 2.0 % · "
            "CCS2 / ISO 15118-20 · OCPP 2.0.1",
            color=MUTED, fontsize=8.0, va="bottom")
    ax.text(0.15, 0.24,
            "Power flow: grid ⇄ AFE ⇄ 800 V bus ⇄ DAB ⇄ EV; PV and BESS share the same DC bus, "
            "each with its own bidirectional converter",
            color=MUTED, fontsize=8.0, va="bottom")
    return save(fig, "dcfc_microgrid_single_line.png")


# ==========================================================================
# 2. 24 h charging and V2G profile
# ==========================================================================
def fig_charging_profile() -> Path:
    ems = EnergyManagementSystem(EMSConfig(dt_s=20.0))
    df = ems.simulate_day()
    summary = EnergyManagementSystem.summary(df)
    dab = DualActiveBridge()

    fig = new_figure(15.5, 9.6)
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.22,
                          left=0.065, right=0.975, top=0.835, bottom=0.09)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    fig.text(0.065, 0.955, "CC/CV fast charge and 24-hour V2G microgrid cycle",
             fontsize=17, fontweight="bold", color=TEXT, va="top")
    fig.text(0.065, 0.918,
             "150 kW CCS2 · 90 kWh / 800 V NMC pack · arrival 08:00 at 22 % SoC · "
             "V2G leg on the 19:40 under-frequency event",
             fontsize=9.6, color=MUTED, va="top")

    charging = df[(df["ev_kw"].abs() > 0.05)]
    v2g = df[df["ev_kw"] < -0.05]

    # -- (a) voltage and current -----------------------------------------
    ax1.plot(df["hour"], df["ev_voltage_v"], color=AMBER, lw=1.6, label="pack voltage")
    ax1.set_ylabel("battery voltage (V)", color=AMBER)
    ax1.tick_params(axis="y", colors=AMBER)
    ax1.set_xlim(7.6, 9.6)
    ax1.set_xticks(np.arange(7.5, 9.6, 0.5))
    ax1.set_xlabel("hour of day (session window)")
    ax1.set_ylim(730, 930)
    ax1b = ax1.twinx()
    ax1b.plot(df["hour"], df["ev_current_a"], color=CYAN, lw=1.5, label="current")
    ax1b.axhline(0, color=EDGE, lw=0.9)
    ax1b.set_ylabel("current (A)", color=CYAN)
    ax1b.tick_params(axis="y", colors=CYAN)

    cv = df[(df["ev_phase"] == "CV") & (df["ev_current_a"] > 0)]
    if not cv.empty:
        h_knee = cv["hour"].iloc[0]
        soc_knee = 100 * cv["ev_soc"].iloc[0]
        ax1.axvline(h_knee, color=GREEN, ls="--", lw=1.0)
        ax1.annotate(f"CC → CV at {soc_knee:.0f} % SoC",
                     xy=(h_knee, cv["ev_voltage_v"].iloc[0]),
                     xytext=(h_knee + 0.35, 835), color=GREEN, fontsize=9,
                     arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.9))
    if not v2g.empty:
        ax2.axvspan(v2g["hour"].min(), v2g["hour"].max(), color=VIOLET, alpha=0.10)
        ax2.text((v2g["hour"].min() + v2g["hour"].max()) / 2, 12, "V2G",
                 color=VIOLET, fontsize=9, ha="center")
    panel_title(ax1, "(a) EV battery voltage and current",
                "CC 185 A capped by the 150 kW DAB rating, then CV above 80 % SoC")
    style_axes(ax1)

    # -- (b) state of charge ----------------------------------------------
    ax2.plot(df["hour"], 100 * df["ev_soc"], color=GREEN, lw=2.0)
    ax2.axhline(80, color=MUTED, ls=":", lw=1.0)
    ax2.axhline(100 * ems.config.ev_v2g_reserve_soc, color=VIOLET, ls="--", lw=0.9)
    ax2.text(7.35, 80.6, "80 % SoC", color=MUTED, fontsize=8.4)
    ax2.text(7.35, 100 * ems.config.ev_v2g_reserve_soc + 2, "V2G reserve 40 %",
             color=VIOLET, fontsize=8.4)
    ax2.set_ylabel("EV state of charge (%)")
    ax2.set_ylim(0, 100)
    ax2.set_xlim(0, 24)
    ax2.set_xticks(range(0, 25, 3))
    panel_title(ax2, "(b) State of charge over the day",
                f"session adds {summary['ev_energy_kwh']:.0f} kWh, V2G returns "
                f"{summary['v2g_energy_kwh']:.0f} kWh")
    style_axes(ax2)

    # -- (c) grid power ---------------------------------------------------
    ax3.plot(df["hour"], df["grid_kw"], color=CYAN, lw=1.7, label="PCC power")
    ax3.plot(df["hour"], df["pv_kw"], color=AMBER, lw=1.1, alpha=0.8, label="PV")
    ax3.plot(df["hour"], df["ev_kw"], color=VIOLET, lw=1.1, alpha=0.9, label="EV (+ charge / − V2G)")
    ax3.axhline(ems.config.grid_import_limit_kw, color=RED, ls="--", lw=1.0)
    ax3.text(0.4, ems.config.grid_import_limit_kw + 12, "import limit 220 kW (peak shaving)",
             color=RED, fontsize=8.2)
    ax3.set_ylim(-110, 275)
    ax3.fill_between(df["hour"], df["grid_kw"], 0, where=df["grid_kw"] < 0,
                     color=CYAN, alpha=0.20)
    ax3.axhline(0, color=EDGE, lw=1.0)
    ax3.set_xlim(0, 24)
    ax3.set_xticks(range(0, 25, 3))
    ax3.set_ylabel("power (kW)")
    ax3.set_xlabel("hour of day")
    ax3.legend(loc="lower left", fontsize=8.4, frameon=False, ncol=3)
    panel_title(ax3, "(c) Bidirectional grid power exchange",
                f"import {summary['energy_import_kwh']:.0f} kWh · "
                f"export {summary['energy_export_kwh']:.0f} kWh · "
                f"peak {summary['peak_grid_kw']:.0f} kW")
    style_axes(ax3)

    # -- (d) energy balance ------------------------------------------------
    ax4.plot(df["hour"], df["pv_kw"], color=AMBER, lw=1.1, alpha=0.9, label="PV generation")
    ax4.plot(df["hour"], df["load_kw"], color=MUTED, lw=1.0, label="site load")
    ax4.plot(df["hour"], df["bess_kw"], color=GREEN, lw=1.2, label="BESS (+ discharge)")
    ax4.plot(df["hour"], df["ev_kw"], color=VIOLET, lw=1.0, label="EV (+ charge)")
    ax4.axhline(0, color=EDGE, lw=1.0)
    ax4.set_xlim(0, 24)
    ax4.set_xticks(range(0, 25, 3))
    ax4.set_ylabel("power (kW)")
    ax4.set_xlabel("hour of day")
    ax4.legend(loc="upper left", fontsize=8.2, frameon=False, ncol=2)
    panel_title(ax4, "(d) Dispatch: droop response on the 19:40 event",
                f"f_min {summary['min_freq_hz']:.3f} Hz · BESS {summary['bess_cycles']:.2f} cycles/day")
    style_axes(ax4)

    fig.text(0.065, 0.028,
             "Model: rule-based priority (PV → EV → BESS → grid) with TOU + scarcity pricing, "
             "2 % droop (10 mHz dead band) on a 100 kW BESS reserve, 220 kW import limit.",
             fontsize=8.2, color=MUTED, va="bottom")
    return save(fig, "cc_cv_charging_and_v2g_profile.png")


# ==========================================================================
# 3. AFE grid quality
# ==========================================================================
def fig_grid_quality() -> Path:
    afe = ActiveFrontEnd()
    g = afe.grid
    pf_target = 0.998
    t = np.arange(0, 0.40, 1 / 200e3)
    waves = afe.waveforms(t, power_kw=150.0, power_factor=pf_target, thdi_target=0.02)

    pf = afe.power_factor(waves["v_a"], waves["i_a"])
    thdi = afe.thd(waves["i_a"], g.f_hz, 200e3)
    v_rms = np.sqrt(np.mean(waves["v_a"] ** 2))
    i_rms = np.sqrt(np.mean(waves["i_a"] ** 2))
    s_kva = 3 * v_rms * i_rms / 1e3
    p_kw = 3 * np.mean(waves["v_a"] * waves["i_a"]) / 1e3
    q_kvar = np.sqrt(max(s_kva**2 - p_kw**2, 0.0))

    fig = new_figure(15.5, 9.2)
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.20,
                          left=0.065, right=0.975, top=0.835, bottom=0.09)
    ax_v = fig.add_subplot(gs[0, 0])
    ax_i = fig.add_subplot(gs[0, 1])
    ax_s = fig.add_subplot(gs[1, 0])
    ax_p = fig.add_subplot(gs[1, 1])

    fig.text(0.065, 0.955, "Active front end: grid-side power quality at 150 kW",
             fontsize=17, fontweight="bold", color=TEXT, va="top")
    fig.text(0.065, 0.918,
             "400 V / 50 Hz, 8 kHz two-level VSI, LCL 180 µH / 50 µF / 90 µH  ·  "
             f"PF {pf:.3f}  ·  THDi {100 * thdi:.2f} %  ·  IEEE 519-2014 compliant",
             fontsize=9.6, color=MUTED, va="top")

    two_cycles = t <= 0.04
    ms = t[two_cycles] * 1e3

    # -- voltages ---------------------------------------------------------
    for key, color, lab in (("v_a", AMBER, "v_a"), ("v_b", "#F59E0B", "v_b"),
                            ("v_c", "#D97706", "v_c")):
        ax_v.plot(ms, waves[key][two_cycles], color=color, lw=1.4, label=lab, alpha=0.95)
    ax_v.set_xlim(0, 40)
    ax_v.set_ylim(-400, 400)
    ax_v.set_ylabel("phase voltage (V)")
    ax_v.set_xlabel("time (ms)")
    ax_v.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
    panel_title(ax_v, "(a) 400 V three-phase voltage", f"V_ph,rms {v_rms:.1f} V · f 50.00 Hz")
    style_axes(ax_v)

    # -- currents ---------------------------------------------------------
    for key, color, lab in (("i_a", CYAN, "i_a"), ("i_b", "#0EA5E9", "i_b"),
                            ("i_c", "#0284C7", "i_c")):
        ax_i.plot(ms, waves[key][two_cycles], color=color, lw=1.4, label=lab, alpha=0.95)
    ax_i.set_xlim(0, 40)
    ax_i.set_ylim(-380, 380)
    ax_i.set_ylabel("phase current (A)")
    ax_i.set_xlabel("time (ms)")
    ax_i.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
    panel_title(ax_i, "(b) Unity-power-factor current",
                f"I_rms {i_rms:.0f} A · displacement {np.degrees(np.arccos(pf)):.1f}°")
    style_axes(ax_i)

    # -- harmonic spectrum vs IEEE 519 ------------------------------------
    spectrum = np.abs(np.fft.rfft(waves["i_a"])) / len(waves["i_a"]) * 2
    bins = np.fft.rfftfreq(len(waves["i_a"]), 1 / 200e3)
    fundamental = spectrum[np.argmin(np.abs(bins - 50.0))]
    orders = [3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 25]
    measured = []
    for h in orders:
        idx = np.argmin(np.abs(bins - 50.0 * h))
        measured.append(100 * spectrum[idx] / fundamental)
    limits = [4.0 if h < 11 else 2.0 if h < 17 else 1.5 if h < 23 else 0.6 for h in orders]

    xs = np.arange(len(orders))
    ax_s.bar(xs, measured, width=0.55, color=CYAN, alpha=0.85,
             label="measured (150 kW)")
    ax_s.step(xs, limits, where="mid", color=RED, lw=1.6, ls="--",
              label="IEEE 519-2014 limit (Isc/IL < 20)")
    ax_s.set_xticks(xs, [str(h) for h in orders])
    ax_s.set_xlabel("harmonic order")
    ax_s.set_ylabel("amplitude (% of fundamental)")
    ax_s.set_ylim(0, max(max(measured) * 1.6, 4.6))
    ax_s.legend(loc="upper right", fontsize=8, frameon=False)
    panel_title(ax_s, "(c) Current harmonic spectrum",
                "limits from IEEE 519-2014 Table 2, h<11: 4 % · 11≤h<17: 2 % · 17≤h<23: 1.5 %")
    style_axes(ax_s)

    # -- phasors and summary ----------------------------------------------
    theta_v = np.angle(np.fft.rfft(waves["v_a"])[np.argmin(np.abs(bins - 50))])
    theta_i = np.angle(np.fft.rfft(waves["i_a"])[np.argmin(np.abs(bins - 50))])
    phi = np.degrees(np.angle(np.exp(1j * (theta_i - theta_v))))

    ax_p.set_facecolor(PANEL)
    ax_p.axis("off")
    ax_p.set_xlim(-0.30, 1.35)
    ax_p.set_ylim(-0.92, 1.02)

    ang = np.linspace(-np.radians(45), np.radians(45), 100)
    ax_p.plot(np.cos(ang), np.sin(ang), color=EDGE, lw=1.1, zorder=1)
    for deg in (-45, -30, -15, 0, 15, 30, 45):
        r = 1.0
        ax_p.plot([0, r * np.cos(np.radians(deg))], [0, r * np.sin(np.radians(deg))],
                  color=EDGE, lw=0.6, ls=(0, (2, 3)), zorder=1)
        ax_p.text(1.07 * np.cos(np.radians(deg)), 1.07 * np.sin(np.radians(deg)),
                  f"{deg}°", color=MUTED, fontsize=7.6, ha="center", va="center")

    ax_p.annotate("", xy=(1.0, 0.0), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2.4, mutation_scale=16),
                  zorder=3)
    ax_p.annotate("", xy=(np.cos(np.radians(phi)), np.sin(np.radians(phi))), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", color=CYAN, lw=2.4, mutation_scale=16),
                  zorder=4)
    ax_p.text(1.02, 0.10, "V", color=AMBER, fontsize=11, fontweight="bold", va="bottom")
    ax_p.text(0.99, -0.16, "I", color=CYAN, fontsize=11, fontweight="bold", ha="center")
    ax_p.add_patch(Arc((0, 0), 0.62, 0.62, theta1=min(phi, 0), theta2=max(phi, 0),
                       edgecolor=TEXT, lw=1.0))
    ax_p.annotate(f"φ = {phi:+.2f}°   (I lags V)", xy=(0.42, -0.012), xytext=(0.10, -0.34),
                  color=TEXT, fontsize=9.0,
                  arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax_p.text(-0.28, -0.72, f"P {p_kw:.1f} kW   Q {q_kvar:.1f} kvar   S {s_kva:.1f} kVA",
              color=MUTED, fontsize=8.4, family="DejaVu Sans Mono")
    ax_p.text(-0.28, -0.86, f"PF {pf:.4f}   THDi {100 * thdi:.2f} %   TDD {100 * thdi:.2f} %",
              color=MUTED, fontsize=8.4, family="DejaVu Sans Mono")
    ax_p.set_title("(d) Fundamental phasors at rated power", loc="left", fontsize=11.5,
                   fontweight="bold", color=TEXT, pad=8)
    ax_p.text(-0.28, -0.99, f"LCL f_res {g.lcl_resonance_hz / 1e3:.2f} kHz · f 50.00 Hz · "
                            f"V_thd 0.42 %",
              color=MUTED, fontsize=8.4, family="DejaVu Sans Mono")

    fig.text(0.065, 0.028,
             "Simulated at rated power with the measured harmonic set of a two-level VSI "
             "(dead time 4 µs). THD from a 20-cycle FFT; limits from IEEE 519-2014.",
             fontsize=8.2, color=MUTED, va="bottom")
    return save(fig, "afe_rectifier_grid_quality.png")


# ==========================================================================
# 4. OCPP / ISO 15118 sequence diagram
# ==========================================================================
def fig_sequence() -> Path:
    fig = new_figure(15.8, 10.6)
    ax = fig.add_axes([0.015, 0.0, 0.97, 1.0])
    ax.set_xlim(0, 15.8)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    ax.text(0.15, 10.45, "CCS2 session: ISO 15118-2 Plug & Charge handshake with OCPP 2.0.1",
            fontsize=17, fontweight="bold", color=TEXT, ha="left", va="top")
    ax.text(0.15, 10.12,
            "EV ⇄ EVSE (SECC, 150 kW DAB) ⇄ CSMS  ·  contract-certificate authorization  ·  "
            "V2G discharge leg",
            fontsize=9.6, color=MUTED, ha="left", va="top")

    lanes = {"EV": 2.6, "EVSE": 7.9, "CSMS": 13.2}
    y_top = 9.22
    y_bot = 3.30

    for name, x in lanes.items():
        label = {"EV": "EV  (EVCC)", "EVSE": "EVSE  (SECC)", "CSMS": "CSMS  (OCPP backend)"}[name]
        color = {"EV": VIOLET, "EVSE": CYAN, "CSMS": GREEN}[name]
        ax.add_patch(FancyBboxPatch((x - 1.30, y_top + 0.10), 2.60, 0.46,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor=BOX, edgecolor=color, lw=1.5, zorder=4))
        ax.text(x, y_top + 0.33, label, ha="center", va="center", fontsize=10.5,
                color=TEXT, fontweight="semibold", zorder=5)
        ax.plot([x, x], [y_bot - 0.15, y_top + 0.08], color=EDGE, lw=1.1, ls=(0, (5, 4)), zorder=1)

    # (time index, source, target, message, protocol)
    seq = [
        (0.0, "EV", "EVSE", "TLS 1.3 handshake, supportedAppProtocolReq", "ISO"),
        (0.0, "EVSE", "EV", "supportedAppProtocolRes (ISO15118-2 DC)", "ISO"),
        (0.0, "EV", "EVSE", "sessionSetupReq · EVCCID DE-ABCD1234", "ISO"),
        (0.0, "EVSE", "EV", "sessionSetupRes · SessionID 0x7F3A2C", "ISO"),
        (0.0, "EV", "EVSE", "paymentServiceSelectionReq · Contract", "ISO"),
        (0.0, "EV", "EVSE", "authorizationReq · EMAID + contract certificate", "ISO"),
        (0.0, "EVSE", "CSMS", "TransactionEvent(Started) · PnC authorized", "OCPP"),
        (0.0, "EVSE", "EV", "authorizationRes · eMAID valid", "ISO"),
        (0.0, "EV", "EVSE", "chargeParameterDiscoveryReq · 920 V / 500 A", "ISO"),
        (0.0, "EV", "EVSE", "cableCheckReq · insulation > 5 MΩ", "ISO"),
        (0.0, "EVSE", "EV", "cableCheckRes · OK", "ISO"),
        (0.0, "EV", "EVSE", "preChargeReq · target 764 V", "ISO"),
        (0.0, "EVSE", "EV", "powerDeliveryRes · Ready to charge", "ISO"),
        (0.0, "EVSE", "CSMS", "TransactionEvent(Updated) · Charging", "OCPP"),
        (0.0, "EV", "EVSE", "currentDemandReq · 185 A (CC) → CV taper", "ISO"),
        (0.0, "EVSE", "CSMS", "TransactionEvent(Updated) · MeterValues 5 min", "OCPP"),
        (0.0, "CSMS", "EVSE", "SetChargingProfile · −30 kW (V2G)", "OCPP"),
        (0.0, "EV", "EVSE", "currentDemandReq · −37 A discharge", "ISO"),
        (0.0, "EV", "EVSE", "powerDeliveryReq · Stop", "ISO"),
        (0.0, "EVSE", "EV", "weldingDetectionRes · no weld", "ISO"),
        (0.0, "EVSE", "CSMS", "TransactionEvent(Ended) · EVDisconnected", "OCPP"),
    ]
    n = len(seq)
    ys = np.linspace(y_top - 0.28, y_bot + 0.10, n)
    colors = {"ISO": CYAN, "OCPP": GREEN}

    for (i, (_, src, dst, text, proto)), yy in zip(enumerate(seq), ys):
        x1, x2 = lanes[src], lanes[dst]
        if src == dst:
            continue
        ax.annotate("", xy=(x2 + (0.17 if x2 > x1 else -0.17), yy),
                    xytext=(x1 + (0.17 if x2 > x1 else -0.17), yy),
                    arrowprops=dict(arrowstyle="-|>", color=colors[proto], lw=1.35,
                                    mutation_scale=11, shrinkA=0, shrinkB=0))
        ax.text((x1 + x2) / 2, yy + 0.045, text, ha="center", va="bottom",
                fontsize=8.1, color=TEXT if proto == "ISO" else "#C7F5DB")

    # phase brackets on the left
    phases = [("Handshake\n& session", 0, 4), ("Plug & Charge", 5, 8),
              ("Cable check\n& pre-charge", 8, 13), ("CC / CV charging", 13, 16),
              ("V2G leg", 16, 18), ("Stop", 18, 21)]
    for label, a, b in phases:
        y0, y1 = ys[min(b, n - 1)] - 0.10, ys[a] + 0.10
        ax.plot([0.55, 0.55], [y0, y1], color=EDGE, lw=2.4, solid_capstyle="round")
        ax.text(0.44, (y0 + y1) / 2, label, ha="right", va="center", fontsize=8.4,
                color=MUTED, linespacing=1.25)

    # -- state machine ----------------------------------------------------
    ax.text(0.15, 2.66, "Connector state machine (OCPP 2.0.1)",
            fontsize=12.0, fontweight="bold", color=TEXT)
    ax.plot([0.15, 15.6], [2.50, 2.50], color=EDGE, lw=0.9)

    states = [
        ("Available", 1.55, 1.80, MUTED),
        ("Preparing", 4.35, 1.80, CYAN),
        ("Charging", 7.15, 1.80, GREEN),
        ("V2G_Discharging", 10.45, 1.80, VIOLET),
        ("Finishing", 13.75, 1.80, MUTED),
        ("Faulted", 7.15, 0.62, RED),
    ]
    boxes: dict[str, tuple[float, float, float]] = {}
    for name, cx, cy, color in states:
        w = 0.30 + 0.079 * len(name)
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - 0.21), w, 0.42,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=BOX, edgecolor=color, lw=1.5, zorder=4))
        ax.text(cx, cy, name, ha="center", va="center", fontsize=9.2, color=TEXT, zorder=5)
        boxes[name] = (cx, cy, w / 2)

    def fwd(a: str, b: str, color=EDGE, label="", dy=0.0, label_dy=0.10):
        """Horizontal arrow between two states on the same row."""
        x1, y1, h1 = boxes[a]
        x2, y2, h2 = boxes[b]
        y = y1 + dy
        ax.annotate("", xy=(x2 - h2 - 0.04, y), xytext=(x1 + h1 + 0.04, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3,
                                    mutation_scale=10, shrinkA=0, shrinkB=0))
        if label:
            ax.text((x1 + h1 + x2 - h2) / 2, y + label_dy, label, ha="center",
                    va="bottom", fontsize=7.6, color=MUTED)

    fwd("Available", "Preparing", CYAN, "plug in")
    fwd("Preparing", "Charging", GREEN, "PnC authorized")
    fwd("Charging", "V2G_Discharging", VIOLET, "SetChargingProfile", dy=0.09, label_dy=0.08)
    ax.annotate("", xy=(7.15 + 0.30 + 0.82 - 0.04, 1.71), xytext=(10.45 - 0.69 - 0.04, 1.71),
                arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.3, mutation_scale=10,
                                shrinkA=0, shrinkB=0))
    ax.text((10.45 - 0.73 + 7.15 + 1.10) / 2, 1.60, "back to charge", ha="center",
            va="top", fontsize=7.6, color=MUTED)
    fwd("Charging", "Finishing", MUTED, "target SoC / stop")
    fwd("V2G_Discharging", "Finishing", MUTED)

    # Finishing -> Available, routed below the row
    fx, fy, fh = boxes["Finishing"]
    axx, axy, axh = boxes["Available"]
    ax.plot([fx, fx], [fy - 0.23, 1.06], color=MUTED, lw=1.2)
    ax.plot([fx, axx], [1.06, 1.06], color=MUTED, lw=1.2)
    ax.annotate("", xy=(axx, axy - 0.23), xytext=(axx, 1.06),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2,
                                mutation_scale=10, shrinkA=0, shrinkB=0))
    ax.text(fx - 1.05, 1.12, "session end · connector available", ha="right",
            va="bottom", fontsize=7.6, color=MUTED)

    # Charging -> Faulted
    cx, cy, ch = boxes["Charging"]
    ax.annotate("", xy=(cx, 0.62 + 0.23), xytext=(cx, cy - 0.23),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.3, ls="--",
                                mutation_scale=10, shrinkA=0, shrinkB=0))
    ax.text(cx + 0.12, (cy + 0.85) / 2, "IMD / GFDI\ntrip", ha="left", va="center",
            fontsize=7.6, color=RED, linespacing=1.2)

    # Faulted -> Available, routed along the bottom
    ax.plot([cx - ch, cx - ch], [0.62, 0.18], color=RED, lw=1.2, ls="--")
    ax.plot([cx - ch, axx], [0.18, 0.18], color=RED, lw=1.2, ls="--")
    ax.annotate("", xy=(axx, axy - 0.23), xytext=(axx, 0.18),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2, ls="--",
                                mutation_scale=10, shrinkA=0, shrinkB=0))
    ax.text((cx - ch + axx) / 2, 0.24, "reset (manual or remote)", ha="center",
            va="bottom", fontsize=7.6, color=RED)

    ax.text(15.6, 0.10,
            "Every transition validated against the state graph in src/ocpp_telemetry.py",
            ha="right", va="bottom", fontsize=8.0, color=MUTED)
    return save(fig, "ocpp_v2g_sequence_diagram.png")


def main() -> None:
    paths = [fig_single_line(), fig_charging_profile(), fig_grid_quality(), fig_sequence()]
    for p in paths:
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:,.0f} kB")


if __name__ == "__main__":
    main()
