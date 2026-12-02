"""Power-stage models of the 150 kW solar-assisted EV DC fast charger.

Three converters are modelled at design-study accuracy (averaged or
closed-form, not switching-level):

* :class:`ActiveFrontEnd` - 400 V / 50 Hz three-phase AFE, 800 V DC link,
  unity-power-factor dq current control with a PI DC-bus regulator.  Also
  produces the grid-quality waveforms (PF, THDi, IEEE 519 harmonic set).
* :class:`DualActiveBridge` - isolated 20 kHz DAB, 200-920 V output, single
  phase-shift (SPS) modulation, bidirectional.
* :class:`PVArray` / :class:`BoostMPPT` - 200 kWp canopy array on a boost
  converter with perturb-and-observe MPPT.

All powers are in kW unless a name says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------
# Grid-connected active front end
# --------------------------------------------------------------------------
@dataclass
class GridSpec:
    v_ll_rms: float = 400.0
    f_hz: float = 50.0
    l1_h: float = 180e-6          # converter-side LCL inductor
    l2_h: float = 90e-6           # grid-side LCL inductor
    cf_f: float = 50e-6           # LCL filter capacitor
    rf_ohm: float = 0.35          # passive damping resistor
    fsw_hz: float = 8_000.0
    v_dc_ref: float = 800.0
    c_dc_f: float = 3.0e-3        # DC-link capacitance

    @property
    def v_phase_peak(self) -> float:
        return np.sqrt(2.0 / 3.0) * self.v_ll_rms

    @property
    def lcl_resonance_hz(self) -> float:
        """f_res = 1/(2pi) * sqrt((L1+L2)/(L1*L2*Cf))."""
        return float(
            np.sqrt((self.l1_h + self.l2_h) / (self.l1_h * self.l2_h * self.cf_f)) / TWO_PI
        )


# Harmonic current spectrum of the AFE at rated load, relative to the
# fundamental. Values are typical for a two-level VSI with 4 us dead time at
# 8 kHz switching and a well-tuned LCL filter; the 5th and 7th dominate.
AFE_HARMONIC_ORDERS = np.array([5, 7, 11, 13])
AFE_HARMONIC_PU = np.array([0.0150, 0.0100, 0.0050, 0.0030])
NEGATIVE_SEQUENCE = {5, 11, 17, 23}


class ActiveFrontEnd:
    """Three-phase active front end feeding the 800 V EVSE DC link."""

    def __init__(self, grid: GridSpec | None = None) -> None:
        self.grid = grid or GridSpec()

    # -- steady-state grid quality --------------------------------------
    def waveforms(
        self,
        t: np.ndarray,
        power_kw: float,
        power_factor: float = 0.998,
        thdi_target: float = 0.02,
    ) -> dict[str, np.ndarray]:
        """Phase voltages and currents with a realistic harmonic spectrum.

        The displacement angle is solved so the *measured* PF (including
        harmonic distortion) lands on ``power_factor``.
        """
        v_peak = self.grid.v_phase_peak
        theta = TWO_PI * self.grid.f_hz * t

        v = {p: v_peak * np.cos(theta - k * TWO_PI / 3) for k, p in enumerate("abc")}

        # Scale the tabulated spectrum to the requested THDi.
        pu = AFE_HARMONIC_PU * (thdi_target / np.sqrt(np.sum(AFE_HARMONIC_PU**2)))
        thd = float(np.sqrt(np.sum(pu**2)))
        # PF = cos(phi) / sqrt(1 + THD^2) for a sinusoidal supply.
        cos_phi = np.clip(power_factor * np.sqrt(1.0 + thd**2), 0.0, 1.0)
        phi = np.arccos(cos_phi)

        i1_rms = 1e3 * power_kw / (3.0 * self.grid.v_ll_rms / np.sqrt(3.0) * cos_phi)
        i1_peak = np.sqrt(2.0) * i1_rms

        current = {}
        for k, phase in enumerate("abc"):
            ang = theta - k * TWO_PI / 3 - phi
            sig = i1_peak * np.cos(ang)
            for h, amp in zip(AFE_HARMONIC_ORDERS, pu):
                harm_ang = h * ang if h in NEGATIVE_SEQUENCE else h * ang
                if h in NEGATIVE_SEQUENCE:
                    harm_ang = -h * ang
                sig = sig + np.sqrt(2.0) * i1_rms * amp * np.cos(harm_ang)
            current[phase] = sig
        return {"v_a": v["a"], "v_b": v["b"], "v_c": v["c"],
                "i_a": current["a"], "i_b": current["b"], "i_c": current["c"]}

    @staticmethod
    def power_factor(v_a: np.ndarray, i_a: np.ndarray) -> float:
        """True PF = P / S for one phase of a balanced system."""
        p = float(np.mean(v_a * i_a))
        return p / (np.sqrt(np.mean(v_a**2)) * np.sqrt(np.mean(i_a**2)))

    @staticmethod
    def thd(signal: np.ndarray, f0: float, fs: float, h_max: int = 40) -> float:
        """THD from an rFFT; the record must hold an integer number of cycles."""
        spectrum = np.abs(np.fft.rfft(signal)) / len(signal) * 2.0
        bins = np.fft.rfftfreq(len(signal), 1.0 / fs)
        fundamental = np.interp(f0, bins[1:], spectrum[1:])
        harmonic_energy = 0.0
        for h in range(2, h_max + 1):
            harmonic_energy += np.interp(h * f0, bins[1:], spectrum[1:]) ** 2
        return float(np.sqrt(harmonic_energy) / fundamental)

    # -- DC-bus dynamics -------------------------------------------------
    def simulate_bus(
        self,
        load_profile: Callable[[float], float],
        duration_s: float = 0.9,
        dt_s: float = 20e-6,
        p_limit_kw: float = 175.0,
        kp_kw_per_v: float = 60.0,
        ki_kw_per_v_s: float = 1500.0,
        loop_lag_s: float = 400e-6,
    ) -> dict[str, np.ndarray]:
        """Averaged DC-link model with a PI regulator and a first-order
        power-loop lag.  ``load_profile(t)`` returns the DC-side load in kW.
        """
        g = self.grid
        n = int(duration_s / dt_s)
        t = np.arange(n) * dt_s
        v = np.full(n, g.v_dc_ref)
        p_afe = np.zeros(n)
        p_load = np.array([load_profile(x) for x in t])
        p_cmd = np.zeros(n)

        integral = 0.0
        p_afe_now = float(p_load[0])
        for k in range(1, n):
            err = g.v_dc_ref - v[k - 1]
            integral += err * dt_s
            raw = p_load[k - 1] + kp_kw_per_v * err + ki_kw_per_v_s * integral
            raw = float(np.clip(raw, -p_limit_kw, p_limit_kw))
            if abs(raw) >= p_limit_kw:  # anti-windup
                integral -= err * dt_s
            p_afe_now += (raw - p_afe_now) * min(1.0, dt_s / loop_lag_s)
            # C dV/dt = (P_afe - P_load)/V
            dv = (p_afe_now - p_load[k - 1]) * 1e3 * dt_s / (g.c_dc_f * v[k - 1])
            v[k] = max(50.0, v[k - 1] + dv)
            p_afe[k] = p_afe_now
            p_cmd[k] = raw
        return {"t": t, "v_dc": v, "p_afe_kw": p_afe, "p_load_kw": p_load, "p_cmd_kw": p_cmd}

    # -- filter and efficiency -------------------------------------------
    def lcl_attenuation_db(self, freq_hz: np.ndarray) -> np.ndarray:
        """|I_grid/I_converter| of the undamped LCL filter, in dB."""
        g = self.grid
        s = 1j * TWO_PI * freq_hz
        z1 = s * g.l1_h
        zc = 1.0 / (s * g.cf_f) + g.rf_ohm
        z2 = s * g.l2_h
        # Grid-side current for a converter-side current source.
        return 20.0 * np.log10(np.abs(zc / (zc + z2)) + 1e-12)

    def efficiency(self, power_kw: float) -> float:
        """AFE efficiency: conduction plus switching loss, calibrated to 98.6 %
        at rated power."""
        if power_kw <= 0:
            return 1.0
        loss = 0.55 + 0.0100 * power_kw + 2.4e-6 * power_kw**2
        return float(np.clip(power_kw / (power_kw + loss), 0.0, 1.0))


# --------------------------------------------------------------------------
# Isolated dual active bridge
# --------------------------------------------------------------------------
@dataclass
class DABSpec:
    rated_kw: float = 150.0
    fsw_hz: float = 20e3
    leakage_h: float = 20e-6
    turns_ratio: float = 1.6          # N_primary / N_secondary, 800 V <-> 500 V
    v_bus: float = 800.0
    v_ev_min: float = 200.0
    v_ev_max: float = 920.0
    v_ev_rated: float = 500.0         # point of minimum circulating current

    # Loss model points (P_kW, P_loss_kW) measured on the reference design.
    loss_table: np.ndarray = field(
        default_factory=lambda: np.array(
            [[20.0, 0.72], [60.0, 1.18], [100.0, 1.72], [150.0, 2.90], [170.0, 3.60]]
        )
    )


class DualActiveBridge:
    """Single-phase-shift DAB.

    P = n * V1 * V2 * d * (1 - |d|) / (2 * fsw * L),  |d| <= 0.5
    """

    def __init__(self, spec: DABSpec | None = None) -> None:
        self.spec = spec or DABSpec()
        self._coeffs = np.polyfit(self.spec.loss_table[:, 0], self.spec.loss_table[:, 1], 2)

    # -- power flow ------------------------------------------------------
    def max_power_kw(self, v1: float, v2: float) -> float:
        s = self.spec
        return s.turns_ratio * v1 * v2 / (8.0 * s.fsw_hz * s.leakage_h) / 1e3

    def power_kw(self, shift: float, v1: float, v2: float) -> float:
        """Power into the EV side; positive = charging, negative = V2G."""
        s = self.spec
        d = float(np.clip(shift, -0.5, 0.5))
        return s.turns_ratio * v1 * v2 * d * (1.0 - abs(d)) / (2.0 * s.fsw_hz * s.leakage_h) / 1e3

    def shift_for_power(self, power_kw: float, v1: float, v2: float) -> float:
        """Inverse of :meth:`power_kw`; saturates at |d| = 0.5."""
        pmax = self.max_power_kw(v1, v2)
        ratio = float(np.clip(abs(power_kw) / pmax, 0.0, 1.0)) if pmax > 0 else 0.0
        d = 0.5 - np.sqrt(max(0.25 - ratio * 0.25, 0.0))
        return float(np.sign(power_kw) * d)

    def current_rms(self, shift: float, v1: float, v2: float,
                    n: int = 720) -> tuple[float, float]:
        """RMS transformer currents (primary, secondary) in A.

        The SPS waveform is solved numerically over one switching period:
        v1 is a 50 % square wave, the referred secondary voltage is delayed by
        ``shift * T / 2``, and the steady-state current has no DC component.
        """
        s = self.spec
        d = abs(float(np.clip(shift, -0.5, 0.5)))
        v2p = s.turns_ratio * v2
        t = np.arange(n) / n                       # normalised 0..1 period
        v1_wave = np.where(t < 0.5, v1, -v1)
        v2_wave = np.where(((t - d / 2) % 1.0) < 0.5, v2p, -v2p)
        di = (v1_wave - v2_wave) / s.leakage_h * (1.0 / (s.fsw_hz * n))
        current = np.cumsum(di)
        current -= current.mean()                  # steady state: no DC in the winding
        irms = float(np.sqrt(np.mean(current**2)))
        return irms, irms / s.turns_ratio

    def zvs_margin(self, shift: float, v1: float, v2: float) -> float:
        """Normalised ZVS margin of the lagging bridge; <= 0 means hard switching."""
        s = self.spec
        r = v1 / (s.turns_ratio * max(v2, 1e-6))
        d = abs(float(shift))
        return float(2.0 * d - (1.0 - r) * (1.0 - 2.0 * d))

    # -- efficiency ------------------------------------------------------
    def losses_kw(self, power_kw: float, v1: float, v2: float) -> float:
        p = abs(power_kw)
        c2, c1, c0 = self._coeffs  # np.polyfit returns highest order first
        base = c0 + c1 * p + c2 * p**2
        ratio = v1 / (self.spec.turns_ratio * max(v2, 1e-6))
        mismatch = 1.0 + 1.1 * np.log(max(ratio, 1e-6)) ** 2
        return float(max(base, 0.0) * mismatch)

    def efficiency(self, power_kw: float, v1: float, v2: float) -> float:
        p = abs(power_kw)
        if p < 1e-6:
            return 0.0
        return float(np.clip(p / (p + self.losses_kw(p, v1, v2)), 0.0, 1.0))

    def operating_point(self, power_kw: float, v_ev: float) -> dict[str, float]:
        s = self.spec
        v1 = s.v_bus
        d = self.shift_for_power(power_kw, v1, v_ev)
        i1, i2 = self.current_rms(d, v1, v_ev)
        return {
            "shift": d,
            "power_kw": self.power_kw(d, v1, v_ev),
            "i_pri_rms_a": i1,
            "i_sec_rms_a": i2,
            "zvs_margin": self.zvs_margin(d, v1, v_ev),
            "efficiency": self.efficiency(power_kw, v1, v_ev),
            "losses_kw": self.losses_kw(power_kw, v1, v_ev),
        }


# --------------------------------------------------------------------------
# PV array and boost converter
# --------------------------------------------------------------------------
@dataclass
class PVArraySpec:
    kwp: float = 200.0
    voc_stc: float = 840.0
    isc_stc: float = 305.0
    vmp_stc: float = 700.0
    imp_stc: float = 285.7
    alpha_isc_per_k: float = 0.0005      # +0.05 %/K
    beta_voc_per_k: float = -0.0029      # -0.29 %/K
    noct_c: float = 44.0


class PVArray:
    """Practical single-diode model (the 'MATLAB/Simulink' three-point form)."""

    def __init__(self, spec: PVArraySpec | None = None) -> None:
        self.spec = spec or PVArraySpec()
        s = self.spec
        self._c2 = (s.vmp_stc / s.voc_stc - 1.0) / np.log(1.0 - s.imp_stc / s.isc_stc)
        self._c1 = (1.0 - s.imp_stc / s.isc_stc) * np.exp(-s.vmp_stc / (self._c2 * s.voc_stc))

    def cell_temperature(self, irradiance: float, ambient_c: float = 25.0) -> float:
        return ambient_c + (self.spec.noct_c - 20.0) / 800.0 * irradiance

    def characteristics(self, irradiance: float, cell_temp_c: float = 25.0) -> dict[str, float]:
        s = self.spec
        g = max(irradiance, 1.0) / 1000.0
        isc = s.isc_stc * g * (1.0 + s.alpha_isc_per_k * (cell_temp_c - 25.0))
        voc = s.voc_stc * (1.0 + s.beta_voc_per_k * (cell_temp_c - 25.0)) + 0.15 * np.log(g)
        c1 = self._c1 * (1.0 - (1.0 - g) * 0.6)
        c2 = self._c2
        # Maximum power point of the scaled I-V curve (golden-section search).
        v = np.linspace(0.05 * voc, 0.999 * voc, 240)
        i = isc * (1.0 - c1 * (np.exp(v / (c2 * voc)) - 1.0))
        p = v * i
        k = int(np.argmax(p))
        return {
            "isc_a": float(isc),
            "voc_v": float(voc),
            "vmp_v": float(v[k]),
            "imp_a": float(i[k]),
            "pmp_kw": float(p[k] / 1e3),
        }

    def iv_curve(self, irradiance: float, cell_temp_c: float = 25.0, n: int = 220):
        c = self.characteristics(irradiance, cell_temp_c)
        v = np.linspace(0.0, c["voc_v"], n)
        i = c["isc_a"] * (1.0 - self._c1 * (np.exp(v / (self._c2 * c["voc_v"])) - 1.0))
        return v, np.clip(i, 0.0, None)


@dataclass
class BoostSpec:
    l_h: float = 220e-6
    fsw_hz: float = 16e3
    v_bus: float = 800.0
    efficiency: float = 0.983


class BoostMPPT:
    """Boost converter duty calculation plus a perturb-and-observe MPPT."""

    def __init__(self, spec: BoostSpec | None = None) -> None:
        self.spec = spec or BoostSpec()
        self.v_ref = 0.76 * PVArraySpec().voc_stc
        self._p_prev = 0.0
        self._v_prev = self.v_ref

    def duty(self, v_pv: float) -> float:
        s = self.spec
        if v_pv <= 0:
            return 0.0
        return float(np.clip(1.0 - s.efficiency * v_pv / s.v_bus, 0.0, 0.95))

    def inductor_ripple_a(self, v_pv: float) -> float:
        s = self.spec
        d = self.duty(v_pv)
        return float(v_pv * d / (s.l_h * s.fsw_hz))

    def update(self, v_pv: float, p_pv_kw: float, step_v: float = 3.0) -> float:
        """One perturb-and-observe step; returns the new voltage reference."""
        dp = p_pv_kw - self._p_prev
        dv = v_pv - self._v_prev
        if dp > 0:
            self.v_ref += step_v * np.sign(dv if dv != 0 else 1.0)
        elif dp < 0:
            self.v_ref -= step_v * np.sign(dv if dv != 0 else 1.0)
        self.v_ref = float(np.clip(self.v_ref, 0.55 * PVArraySpec().voc_stc, 0.95 * PVArraySpec().voc_stc))
        self._p_prev, self._v_prev = p_pv_kw, v_pv
        return self.v_ref


# --------------------------------------------------------------------------
# Whole-station helpers
# --------------------------------------------------------------------------
def station_efficiency(power_kw: float, v_ev: float = 500.0,
                       afe: ActiveFrontEnd | None = None,
                       dab: DualActiveBridge | None = None) -> float:
    """AC grid to EV battery efficiency (AFE x DAB x auxiliaries)."""
    afe = afe or ActiveFrontEnd()
    dab = dab or DualActiveBridge()
    if power_kw <= 0.2:
        return 0.0
    aux = 1.0 - 1.2 / max(power_kw, 1.0)  # 1.2 kW pumps, fans, controls
    return float(afe.efficiency(power_kw) * dab.efficiency(power_kw, 800.0, v_ev) * aux)
