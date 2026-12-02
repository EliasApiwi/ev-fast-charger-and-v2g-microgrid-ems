"""Lumped-parameter lithium-ion pack model.

Used by the DAB charger, the EMS and the charging-profile study. The pack is
described by a SoC-dependent open-circuit voltage (OCV) look-up table, a
lumped DC series resistance that carries both the ohmic and the polarisation
voltage drop, and a single thermal node. With the parameters below the
constant-current phase of a 150 kW session ends at 80 % SoC, which is the
behaviour of an 800 V-class NMC vehicle on a 150 kW CCS2 charger.

Sign convention: positive current flows *into* the pack (charge), negative
current is discharge (V2G).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Open-circuit voltage of a high-nickel NMC cell (C/20, 25 degC).
NMC_OCV_SOC = np.array(
    [0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
)
NMC_OCV_CELL_V = np.array(
    [3.30, 3.44, 3.52, 3.62, 3.68, 3.73, 3.78, 3.84, 3.90, 3.94, 4.02, 4.20]
)


@dataclass(eq=False)
class PackSpec:
    """Nameplate data of one battery pack."""

    name: str
    series_cells: int
    capacity_kwh: float
    dc_resistance_ohm: float
    max_charge_a: float
    max_discharge_a: float
    cell_nominal_v: float = 3.70
    cell_max_v: float = 4.15
    cell_min_v: float = 3.00
    thermal_capacity_kj_per_k: float = 95.0
    thermal_resistance_k_per_w: float = 1.8
    ocv_soc: np.ndarray = field(default_factory=lambda: NMC_OCV_SOC.copy())
    ocv_cell_v: np.ndarray = field(default_factory=lambda: NMC_OCV_CELL_V.copy())

    @property
    def nominal_voltage(self) -> float:
        return self.series_cells * self.cell_nominal_v

    @property
    def max_voltage(self) -> float:
        return self.series_cells * self.cell_max_v

    @property
    def min_voltage(self) -> float:
        return self.series_cells * self.cell_min_v

    @property
    def capacity_ah(self) -> float:
        return 1e3 * self.capacity_kwh / self.nominal_voltage


# 90 kWh, 216s1p 800 V-class NMC pack (passenger EV).
EV_800V = PackSpec(
    name="EV 800 V-class NMC (90 kWh)",
    series_cells=216,
    capacity_kwh=90.0,
    dc_resistance_ohm=0.2711,
    max_charge_a=300.0,
    max_discharge_a=300.0,
)

# 400 V-class pack, exercises the low end of the DAB voltage window.
EV_400V = PackSpec(
    name="EV 400 V-class NMC (64 kWh)",
    series_cells=108,
    capacity_kwh=64.0,
    dc_resistance_ohm=0.11,
    max_charge_a=400.0,
    max_discharge_a=400.0,
)

# Stationary BESS sitting directly on the 800 V DC bus (LFP chemistry).
BESS_800V = PackSpec(
    name="Stationary BESS LFP (250 kWh)",
    series_cells=250,
    capacity_kwh=250.0,
    dc_resistance_ohm=0.06,
    max_charge_a=190.0,
    max_discharge_a=190.0,
    cell_nominal_v=3.20,
    cell_max_v=3.65,
    cell_min_v=2.80,
    thermal_capacity_kj_per_k=420.0,
    thermal_resistance_k_per_w=0.35,
    ocv_soc=np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]),
    ocv_cell_v=np.array([3.00, 3.22, 3.26, 3.28, 3.30, 3.32, 3.33, 3.36, 3.55]),
)


class BatteryPack:
    """Stateful pack: SoC, terminal voltage, current and cell temperature."""

    def __init__(
        self,
        spec: PackSpec,
        soc: float = 0.5,
        temperature_c: float = 25.0,
        ambient_c: float = 25.0,
    ) -> None:
        self.spec = spec
        self.soc = float(np.clip(soc, 0.0, 1.0))
        self.temperature_c = temperature_c
        self.ambient_c = ambient_c
        self.current_a = 0.0

    # -- electrical -----------------------------------------------------
    def ocv(self, soc: float | None = None) -> float:
        soc = self.soc if soc is None else soc
        cell = float(np.interp(soc, self.spec.ocv_soc, self.spec.ocv_cell_v))
        return cell * self.spec.series_cells

    def terminal_voltage(self, current_a: float, soc: float | None = None) -> float:
        """V_term = OCV(SoC) + I*R; R carries ohmic plus polarisation drop."""
        return self.ocv(soc) + current_a * self.spec.dc_resistance_ohm

    def soc_from_ocv(self, ocv_v: float) -> float:
        cell = ocv_v / self.spec.series_cells
        return float(np.interp(cell, self.spec.ocv_cell_v, self.spec.ocv_soc))

    def power_kw(self, current_a: float | None = None) -> float:
        current = self.current_a if current_a is None else current_a
        return self.terminal_voltage(current) * current / 1e3

    def energy_kwh(self) -> float:
        return self.soc * self.spec.capacity_kwh

    def cv_current(self, cv_voltage: float) -> float:
        """Current accepted when the terminal is held at ``cv_voltage``."""
        current = (cv_voltage - self.ocv()) / self.spec.dc_resistance_ohm
        return float(np.clip(current, 0.0, self.spec.max_charge_a))

    # -- limits ---------------------------------------------------------
    def max_charge_current(self, soc: float | None = None) -> float:
        """Charge current limit: nameplate, tapered above 90 % SoC."""
        soc = self.soc if soc is None else soc
        derate = 1.0 if soc < 0.90 else max(0.0, (0.99 - soc) / 0.09)
        return self.spec.max_charge_a * derate

    def max_discharge_current(self, soc: float | None = None) -> float:
        soc = self.soc if soc is None else soc
        derate = 1.0 if soc > 0.08 else max(0.0, soc / 0.08)
        return self.spec.max_discharge_a * derate

    # -- integration ----------------------------------------------------
    def step(self, current_a: float, dt_s: float) -> None:
        """Advance the pack by ``dt_s`` seconds at ``current_a``."""
        self.current_a = float(current_a)
        ah = current_a * dt_s / 3600.0
        self.soc = float(np.clip(self.soc + ah / self.spec.capacity_ah, 0.0, 1.0))

        loss_w = current_a**2 * self.spec.dc_resistance_ohm
        heat_w = loss_w + 0.004 * abs(current_a)
        cooling = (self.temperature_c - self.ambient_c) / self.spec.thermal_resistance_k_per_w
        self.temperature_c += (heat_w - cooling) * dt_s / (self.spec.thermal_capacity_kj_per_k * 1e3)

    def state(self) -> dict[str, float]:
        return {
            "soc": self.soc,
            "voltage_v": self.terminal_voltage(self.current_a),
            "current_a": self.current_a,
            "power_kw": self.power_kw(),
            "temperature_c": self.temperature_c,
            "energy_kwh": self.energy_kwh(),
        }

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"BatteryPack({self.spec.name!r}, soc={self.soc:.1%}, "
            f"V={self.terminal_voltage(self.current_a):.1f} V)"
        )
