"""Energy management, tariff logic and fast-charge control.

The :class:`EnergyManagementSystem` runs a 24-hour dispatch simulation over the
station's four energy actors - PV canopy, stationary BESS, utility grid and the
EV - at a fixed control step. It combines

* a rule-based priority stack (PV self-consumption -> EV -> BESS -> grid),
* dynamic time-of-use pricing with a scarcity surcharge driven by frequency,
* frequency droop regulation executed by the BESS,
* peak shaving against the site import limit, and
* a CC/CV lithium-ion charge controller with a power ceiling.

Sign conventions used throughout
    p_ev_kw   > 0  EV charging (load),   < 0  V2G discharge (source)
    p_bess_kw > 0  BESS discharging,     < 0  BESS charging
    p_grid_kw > 0  import from utility,  < 0  export to utility
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .battery_model import BESS_800V, EV_800V, BatteryPack, PackSpec
from .power_converters import ActiveFrontEnd, BoostMPPT, PVArray


# --------------------------------------------------------------------------
# Tariff
# --------------------------------------------------------------------------
@dataclass
class TariffSpec:
    """French/European commercial TOU tariff with a real-time scarcity term."""

    valley_eur_kwh: float = 0.112
    shoulder_eur_kwh: float = 0.185
    peak_eur_kwh: float = 0.318
    feed_in_eur_kwh: float = 0.072
    valley_hours: tuple[float, float] = (0.0, 7.0)
    peak_hours: tuple[float, float] = (17.0, 21.0)
    scarcity_gain_eur_per_hz: float = 1.6   # dynamic component per Hz below 49.9 Hz
    scarcity_threshold_hz: float = 49.90


class TariffSchedule:
    def __init__(self, spec: TariffSpec | None = None) -> None:
        self.spec = spec or TariffSpec()

    def base_price(self, hour: float) -> float:
        s = self.spec
        if s.valley_hours[0] <= hour < s.valley_hours[1]:
            return s.valley_eur_kwh
        if s.peak_hours[0] <= hour < s.peak_hours[1]:
            return s.peak_eur_kwh
        return s.shoulder_eur_kwh

    def price(self, hour: float, frequency_hz: float) -> float:
        """TOU price plus a scarcity surcharge when the grid is short."""
        s = self.spec
        shortage = max(0.0, s.scarcity_threshold_hz - frequency_hz)
        return self.base_price(hour) + s.scarcity_gain_eur_per_hz * shortage

    def export_price(self, hour: float) -> float:
        return self.spec.feed_in_eur_kwh


# --------------------------------------------------------------------------
# Frequency droop
# --------------------------------------------------------------------------
@dataclass
class DroopSpec:
    """2 % droop with a +/-10 mHz dead band and a 100 kW reserve."""

    f_nominal: float = 50.0
    deadband_hz: float = 0.010
    full_activation_hz: float = 0.100
    reserve_kw: float = 100.0


class FrequencyDroop:
    def __init__(self, spec: DroopSpec | None = None) -> None:
        self.spec = spec or DroopSpec()

    def response_kw(self, frequency_hz: float, headroom_kw: float = 1e9) -> float:
        """Power to inject (+), absorb (-), or 0 inside the dead band."""
        s = self.spec
        delta = s.f_nominal - frequency_hz
        if abs(delta) <= s.deadband_hz:
            return 0.0
        frac = (abs(delta) - s.deadband_hz) / (s.full_activation_hz - s.deadband_hz)
        power = np.sign(delta) * min(frac, 1.0) * s.reserve_kw
        return float(np.clip(power, -headroom_kw, headroom_kw))


# --------------------------------------------------------------------------
# CC / CV charge controller
# --------------------------------------------------------------------------
@dataclass
class CCCVSpec:
    cc_current_a: float = 185.0
    power_limit_kw: float = 150.0
    taper_c: float = 0.05          # end of CV at 5 % of nominal capacity
    target_soc: float = 0.90


class CCCVCharger:
    """Constant-current / constant-voltage fast-charge controller.

    CC is current limited and capped by the 150 kW converter rating; CV holds
    the pack at its maximum voltage and ends when the current tapers below
    ``taper_c`` x C. The model parameters put the CC->CV knee at 80 % SoC.
    """

    def __init__(self, spec: CCCVSpec | None = None) -> None:
        self.spec = spec or CCCVSpec()
        self.phase = "IDLE"

    def _taper_a(self, pack: BatteryPack) -> float:
        return self.spec.taper_c * pack.spec.capacity_ah

    def command(self, pack: BatteryPack) -> tuple[float, str]:
        """Return (current A, phase) for the next control step."""
        s = self.spec
        if pack.soc >= s.target_soc:
            self.phase = "COMPLETE"
            return 0.0, self.phase

        v_max = pack.spec.max_voltage
        r = pack.spec.dc_resistance_ohm
        ocv = pack.ocv()
        # Largest current whose *terminal* power stays on the converter ceiling:
        # I*(OCV + I*R) = P  ->  I = (-OCV + sqrt(OCV^2 + 4RP)) / (2R)
        i_power = (-ocv + np.sqrt(ocv**2 + 4.0 * r * 1e3 * s.power_limit_kw)) / (2.0 * r)
        i_limited = min(s.cc_current_a, i_power)
        if pack.terminal_voltage(i_limited) >= v_max - 0.5:
            i_cv = pack.cv_current(v_max)
            if i_cv <= self._taper_a(pack):
                self.phase = "COMPLETE"
                return 0.0, self.phase
            self.phase = "CV"
            return min(i_cv, s.cc_current_a), self.phase

        self.phase = "CC"
        return min(i_limited, pack.max_charge_current()), self.phase


# --------------------------------------------------------------------------
# Site profiles
# --------------------------------------------------------------------------
def clear_sky_irradiance(hour: float) -> float:
    """Simple clear-sky GHI model for a latitude-45 deg site, W/m2."""
    day = 12.0
    if hour <= 6.2 or hour >= 18.4:
        return 0.0
    s = np.sin(np.pi * (hour - 6.2) / (18.4 - 6.2))
    return float(1050.0 * s**1.35)


def ambient_temperature(hour: float) -> float:
    return float(16.0 + 9.0 * np.sin(np.pi * (hour - 9.0) / 12.0))


SITE_LOAD_KNOTS_H = np.array([0.0, 6.0, 7.0, 8.0, 12.0, 17.0, 18.6, 19.0, 22.0, 24.0])
SITE_LOAD_KNOTS_KW = np.array([38.0, 38.0, 56.0, 78.0, 104.0, 98.0, 96.0, 24.0, 24.0, 34.0])


def site_load_kw(hour: float) -> float:
    """Retail/office site load in kW (the charger's host building)."""
    return float(np.interp(hour, SITE_LOAD_KNOTS_H, SITE_LOAD_KNOTS_KW))


def grid_frequency(hour: float) -> float:
    """Deterministic 50 Hz trace: held inside the droop dead band all day,
    except the 19:40 under-frequency event."""
    dip = -0.058 * np.exp(-(((hour - 19.4) / 0.55) ** 2))
    wander = 0.0045 * np.sin(2 * np.pi * hour / 7.3) + 0.0025 * np.sin(2 * np.pi * hour / 2.9)
    return float(50.0 + dip + wander)


# --------------------------------------------------------------------------
# EMS
# --------------------------------------------------------------------------
@dataclass
class EMSConfig:
    v2g_mode: str = "bidirectional"        # "off" | "unidirectional" | "bidirectional"
    grid_import_limit_kw: float = 220.0    # peak-shaving setpoint
    grid_export_limit_kw: float = 180.0    # injection cap at the PCC
    ev_target_soc: float = 0.90
    ev_v2g_reserve_soc: float = 0.40
    ev_v2g_max_kw: float = 30.0
    bess_max_kw: float = 100.0
    bess_reserve_soc: float = 0.15
    bess_ceiling_soc: float = 0.95
    valley_charge_target_soc: float = 0.70
    valley_charge_kw: float = 55.0
    v2g_price_floor_eur_kwh: float = 0.30
    ev_arrival_h: float = 8.0
    ev_departure_h: float = 20.5
    ev_initial_soc: float = 0.22
    dt_s: float = 20.0


class EnergyManagementSystem:
    """Rule-based + dynamic-tariff dispatch with peak shaving and droop."""

    def __init__(
        self,
        config: EMSConfig | None = None,
        tariff: TariffSchedule | None = None,
        droop: FrequencyDroop | None = None,
        pv_array: PVArray | None = None,
        ev_spec: PackSpec = EV_800V,
        bess_spec: PackSpec = BESS_800V,
    ) -> None:
        self.config = config or EMSConfig()
        self.tariff = tariff or TariffSchedule()
        self.droop = droop or FrequencyDroop()
        self.pv = pv_array or PVArray()
        self.boost = BoostMPPT()
        self.afe = ActiveFrontEnd()
        self.ev_spec = ev_spec
        self.bess_spec = bess_spec

    # -- single control step --------------------------------------------
    def _dispatch(
        self,
        hour: float,
        irradiance_wm2: float,
        ev: BatteryPack,
        bess: BatteryPack,
        charger: CCCVCharger,
        frequency_hz: float,
        connected: bool,
    ) -> dict[str, float | str]:
        c = self.config
        price = self.tariff.price(hour, frequency_hz)

        cell_t = self.pv.cell_temperature(irradiance_wm2, ambient_temperature(hour))
        p_pv = self.pv.characteristics(irradiance_wm2, cell_t)["pmp_kw"] * self.boost.spec.efficiency
        p_load = site_load_kw(hour)

        # --- EV: charge, hold, or V2G ---------------------------------
        p_ev = 0.0
        ev_phase = "PARKED"
        ev_v = ev.ocv()
        ev_i = 0.0
        if connected:
            expensive = price >= c.v2g_price_floor_eur_kwh or frequency_hz < 49.93
            if (
                c.v2g_mode == "bidirectional"
                and expensive
                and ev.soc > c.ev_v2g_reserve_soc
            ):
                p_ev = -c.ev_v2g_max_kw
                ev_i = -1e3 * c.ev_v2g_max_kw / max(ev.ocv(), 1.0)
                ev_phase = "V2G_DISCHARGING"
            elif expensive:
                ev_phase = "HOLD"          # no charging at peak price
            else:
                current, ev_phase = charger.command(ev)
                if current > 0:
                    ev_i = current
                    p_ev = ev.terminal_voltage(ev_i) * ev_i / 1e3
            ev_v = ev.terminal_voltage(ev_i)

        # --- BESS: valley fill, PV soak, shaving, droop, peak export --
        p_bess = 0.0
        net = p_load + p_ev - p_pv

        if hour < 7.0 and bess.soc < c.valley_charge_target_soc:
            p_bess = -min(c.valley_charge_kw, c.bess_max_kw * (c.valley_charge_target_soc - bess.soc) * 8)
        if p_pv > p_load + max(p_ev, 0.0) + 5.0 and bess.soc < c.bess_ceiling_soc:
            surplus = p_pv - p_load - max(p_ev, 0.0) - 5.0
            p_bess = -min(max(surplus, 0.0), c.bess_max_kw)
        if net > c.grid_import_limit_kw:
            p_bess = max(p_bess, min(net - c.grid_import_limit_kw, c.bess_max_kw))
        if 17.0 <= hour < 21.0 and bess.soc > 0.35 and price > 0.25:
            p_bess = max(p_bess, min(60.0, c.bess_max_kw))

        headroom = c.bess_max_kw
        p_bess += self.droop.response_kw(frequency_hz, headroom)

        # SoC + converter limits (positive p_bess discharges the pack)
        max_discharge = min(c.bess_max_kw, 1e3 * bess.max_discharge_current() * bess.ocv() / 1e3)
        max_charge = min(c.bess_max_kw, 1e3 * bess.max_charge_current() * bess.ocv() / 1e3)
        if bess.soc <= c.bess_reserve_soc:
            p_bess = min(p_bess, 0.0)       # empty: block further discharge
        if bess.soc >= c.bess_ceiling_soc:
            p_bess = max(p_bess, 0.0)       # full: block further charging
        p_bess = float(np.clip(p_bess, -max_charge, max_discharge))

        # --- PCC balance and export curtailment -----------------------
        p_grid = p_load + p_ev - p_bess - p_pv
        if p_grid < -c.grid_export_limit_kw:
            curtail = -c.grid_export_limit_kw - p_grid
            p_pv = max(p_pv - curtail, 0.0)
            p_grid = p_load + p_ev - p_bess - p_pv

        return {
            "price_eur_kwh": price,
            "pv_kw": float(p_pv),
            "load_kw": float(p_load),
            "ev_kw": float(p_ev),
            "ev_voltage_v": float(ev_v),
            "ev_current_a": float(ev_i),
            "ev_soc": float(ev.soc),
            "ev_phase": ev_phase,
            "bess_kw": float(p_bess),
            "bess_soc": float(bess.soc),
            "grid_kw": float(p_grid),
            "freq_hz": float(frequency_hz),
            "irradiance_wm2": float(irradiance_wm2),
        }

    # -- 24 h run --------------------------------------------------------
    def simulate_day(
        self,
        irradiance_scale: float = 1.0,
        peak_tariff_eur_kwh: float | None = None,
        ev_initial_soc: float | None = None,
        v2g_mode: str | None = None,
        dt_s: float | None = None,
    ) -> pd.DataFrame:
        c = self.config
        if peak_tariff_eur_kwh is not None:
            self.tariff.spec.peak_eur_kwh = float(peak_tariff_eur_kwh)
        if v2g_mode is not None:
            c.v2g_mode = v2g_mode
        soc0 = c.ev_initial_soc if ev_initial_soc is None else float(ev_initial_soc)
        dt = c.dt_s if dt_s is None else float(dt_s)

        ev = BatteryPack(self.ev_spec, soc=soc0)
        bess = BatteryPack(self.bess_spec, soc=0.45)
        charger = CCCVCharger(CCCVSpec(target_soc=c.ev_target_soc))

        steps = int(round(24 * 3600 / dt))
        rows: list[dict[str, float | str]] = []
        for k in range(steps):
            hour = k * dt / 3600.0
            irradiance = clear_sky_irradiance(hour) * irradiance_scale
            connected = c.ev_arrival_h <= hour < c.ev_departure_h
            freq = grid_frequency(hour)

            row = self._dispatch(hour, irradiance, ev, bess, charger, freq, connected)
            rows.append({"hour": hour, **row})

            # Integrate the packs after the dispatch decision.
            if connected:
                ev.step(row["ev_current_a"], dt)
            bess.step(-row["bess_kw"] * 1e3 / max(bess.ocv(), 1.0), dt)

        df = pd.DataFrame(rows)
        df["dt_h"] = dt / 3600.0
        df["grid_kwh"] = df["grid_kw"] * df["dt_h"]
        df["ev_kwh"] = df["ev_kw"] * df["dt_h"]
        df["bess_kwh"] = df["bess_kw"] * df["dt_h"]
        df["pv_kwh"] = df["pv_kw"] * df["dt_h"]
        df["cost_eur"] = np.where(
            df["grid_kw"] >= 0,
            df["grid_kw"] * df["dt_h"] * df["price_eur_kwh"],
            df["grid_kw"] * df["dt_h"] * self.tariff.spec.feed_in_eur_kwh,
        )
        return df

    # -- key figures -----------------------------------------------------
    @staticmethod
    def summary(df: pd.DataFrame) -> dict[str, float]:
        charge = df["ev_kw"].clip(lower=0).sum() * df["dt_h"].iloc[0]
        v2g = -df["ev_kw"].clip(upper=0).sum() * df["dt_h"].iloc[0]
        return {
            "energy_import_kwh": float(df["grid_kw"].clip(lower=0).sum() * df["dt_h"].iloc[0]),
            "energy_export_kwh": float(-df["grid_kw"].clip(upper=0).sum() * df["dt_h"].iloc[0]),
            "pv_energy_kwh": float(df["pv_kwh"].sum()),
            "ev_energy_kwh": float(charge),
            "v2g_energy_kwh": float(v2g),
            "peak_grid_kw": float(df["grid_kw"].max()),
            "peak_grid_min_kw": float(df["grid_kw"].min()),
            "cost_eur": float(df["cost_eur"].sum()),
            "bess_cycles": float(abs(df["bess_kwh"]).sum() / (2 * BESS_800V.capacity_kwh)),
            "min_freq_hz": float(df["freq_hz"].min()),
        }
