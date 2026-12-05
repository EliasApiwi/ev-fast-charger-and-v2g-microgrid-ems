[![CI](https://github.com/iliasskjaja/ev-fast-charger-and-v2g-microgrid-ems/actions/workflows/ci.yml/badge.svg)](https://github.com/iliasskjaja/ev-fast-charger-and-v2g-microgrid-ems/actions/workflows/ci.yml)

# 150 kW Solar-Assisted CCS2 DC Fast-Charging Station with Bidirectional V2G Microgrid

A grid-connected 150 kW EV fast-charging station with a 200 kWp PV canopy, a
250 kWh stationary battery and vehicle-to-grid capability: 400 V three-phase
active front end into a regulated 800 V DC bus, isolated 20 kHz DAB to the
CCS2 connector, rule-based/dynamic-tariff energy management with frequency
droop, and an OCPP 2.0.1 + ISO 15118 Plug & Charge stack. Everything in this
repository is a parametrised engineering model plus an interactive simulator;
no measurement data is presented as real-site telemetry.

![Single-line diagram of the 150 kW station](assets/dcfc_microgrid_single_line.png)

![CC/CV fast charge and 24-hour V2G microgrid cycle](assets/cc_cv_charging_and_v2g_profile.png)

![Active front end grid-side power quality](assets/afe_rectifier_grid_quality.png)

![CCS2 ISO 15118 / OCPP 2.0.1 sequence diagram](assets/ocpp_v2g_sequence_diagram.png)

## Specifications

| Subsystem | Rating | Key figures |
|---|---|---|
| Grid connection | 22 kV / 400 V, 50 Hz, 400 kVA Dyn11 | THDi 2.0 %, PF 0.998 |
| Active front end | 3-phase 2-level IGBT, 8 kHz, 160 kVA | 98.6 % @ 150 kW, LCL 180 µH/50 µF/90 µH, f_res 2.91 kHz |
| DC link | 800 V, 3 mF | −1.7 % / +0.5 % across 20 → 150 kW load steps |
| PV canopy + boost | 200 kWp, 16 kHz MPPT (P&O) | 172 kW at 900 W/m², 45 °C cell; 98.3 % converter |
| Stationary BESS | 250 kWh LFP, 100 kW buck-boost | 0.6 equivalent cycles/day |
| Isolated DC/DC | DAB, 20 kHz, 20 µH, n = 1.6 | 98.1 % @ 150 kW, V2G capable |
| EV interface | CCS2 / ISO 15118-2 / -20 | 200–920 V DC, 500 A max |
| Charging protocol | OCPP 1.6J and 2.0.1 | state machine + meter values |
| Whole station | 150 kW | 95.9 % AC-to-DC at rated load |

## Converter models and equations

**Active front end.** Averaged model with a dq current loop, PI DC-bus
regulator and first-order power-loop lag. The bus is sized from
$C\,dV_{dc}/dt = (P_{afe} - P_{load})/V_{dc}$, and the LCL filter resonance is

$$f_{res} = \frac{1}{2\pi}\sqrt{\frac{L_1+L_2}{L_1 L_2 C_f}} = 2.91\ \text{kHz},$$

below half the 8 kHz switching frequency, as required. Grid current is
synthesised with the measured harmonic set of a two-level VSI (4 µs dead
time) and the displacement angle is solved so the true power factor

$$\text{PF} = \frac{P}{S} = \frac{\cos\varphi}{\sqrt{1+\text{THD}_i^2}}$$

lands on 0.998 at 2.0 % THDi.

**Dual active bridge.** Single phase-shift modulation, $\lvert d\rvert \le 0.5$:

$$P = \frac{n\,V_1 V_2\, d\,(1-\lvert d\rvert)}{2 f_s L}.$$

With $n = 1.6$, $f_s = 20$ kHz and $L = 20$ µH the bridge delivers 200 kW at
800/500 V, so 150 kW needs only $d = 0.25$ — 228 A RMS primary current and
ZVS across 350–700 V. At 200 V the ceiling is 80 kW (400 A), which matches the
CCS2 current limit rather than the converter.

**PV boost + MPPT.** Practical three-point single-diode model
($I_{sc}, V_{oc}, V_{mp}, I_{mp}$ at STC) with irradiance/temperature scaling;
the boost follows $V_{bus} = V_{pv}/(1-D)$ and perturb-and-observe tracking.

**Battery and charge control.** $V_{term} = \text{OCV}(SoC) + I R_{dc}$ with a
lumped 0.271 Ω pack resistance, so a 185 A constant-current phase turns into
constant voltage exactly when the terminal reaches 4.15 V/cell × 216 cells —
80 % SoC. $dSoC/dt = I/(3600 Q)$.

**Frequency droop (BESS).** 2 % droop, ±10 mHz dead band, 100 kW reserve:

$$\Delta P = \frac{\lvert \Delta f\rvert - f_{db}}{f_{full} - f_{db}}\cdot P_{res}\ \text{sgn}(\Delta f).$$

## Efficiency

Losses are conduction + switching terms calibrated to the reference design:

| Load | AFE | DAB (500 V) | Station AC→DC |
|---|---|---|---|
| 20 kW | 96.4 % | 96.4 % | 87.3 % |
| 60 kW | 98.1 % | 98.2 % | 94.4 % |
| 100 kW | 98.5 % | 98.3 % | 95.6 % |
| 150 kW | 98.6 % | 98.1 % | 95.9 % |

The station figure multiplies AFE × DAB by a 1.2 kW auxiliary load (pumps,
fans, controls), which is why it collapses at low power. The DAB efficiency
includes a voltage-ratio penalty: at 200 V the circulating current costs about
1.5 points (95.5 % at 150 kW), which is why the loss model is a function of
both power and voltage.

## Grid-quality compliance (IEEE 519-2014, Table 2)

| Order | Measured (% of fundamental) | Limit for $I_{sc}/I_L < 20$ |
|---|---|---|
| 5 | 1.50 | 4.0 |
| 7 | 1.00 | 4.0 |
| 11 | 0.50 | 2.0 |
| 13 | 0.30 | 2.0 |
| THDi / TDD | 2.00 | 5.0 (TDD) |
| Voltage THD | 0.42 | 8.0 (LV) |

Note that IEEE 519 limits current distortion at the point of common coupling
and scales with the short-circuit ratio; the numbers above are the design
target for this site, not a measurement.

## Protection and interlocks

| Function | Setting | Action |
|---|---|---|
| Insulation monitoring (IMD) | trip < 500 kΩ | open K1/K2, `Faulted`, OCPP `GroundFailure` |
| DC ground-fault detection | 30 mA residual | trip and latch |
| Pre-charge | 50 Ω, 3 s, ΔV < 10 V | K3 closes before K1/K2 |
| Contactor sequence | pre-charge → main → weld check | interlocked in firmware state machine |
| Over-temperature | 55 °C pack / 70 °C heatsink | power derating |
| AFE anti-islanding | loss of mains < 100 ms | open Q1 MV, stop PWM |
| Arc-fault / over-current | 1.2 × rated, 10 ms | trip |
| Cable check (ISO 15118) | R_iso > 5 MΩ | refuse session |
| Welding detection | < 10 V residual | refuse connector release |

## Repository layout

```
src/
  power_converters.py      AFE, DAB, PV array, boost MPPT, station efficiency
  battery_model.py         pack OCV/thermal model, EV and BESS nameplates
  ems_v2g_controller.py    tariff, droop, CC/CV charger, 24 h dispatch
  ocpp_telemetry.py        OCPP 1.6J/2.0.1 frames, ISO 15118 PnC logs, state machine
app.py                     Streamlit simulator (dark industrial UI)
scripts/generate_diagrams.py  builds the four 300 DPI figures in assets/
```

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py                       # simulator on http://localhost:8501
python3 scripts/generate_diagrams.py       # regenerate assets/*.png
```

The dashboard takes solar irradiance, the grid peak tariff, the EV initial SoC
and the V2G mode, then shows DC-bus regulation under load steps, the CC/CV
charging curves with the 80 % knee marked, and the 24-hour grid exchange with
the dispatch behind it.

## A day in the simulation (default scenario)

EV arrives at 08:00 with 22 % SoC, charges at 150 kW, crosses into CV at 80 %
and reaches 90 % in about 27 minutes. PV peaks at 191 kW; the BESS soaks the
midday surplus and covers the 19:40 under-frequency event (49.90 Hz, 44 kW of
droop response); the EV discharges 47 kWh back to the site between 17:00 and
18:34.

| Metric | Value |
|---|---|
| PV yield | 1 398 kWh |
| Grid import / export | 546 / 462 kWh |
| EV energy delivered / V2G returned | 66.7 / 47.2 kWh |
| Peak site demand | 156 kW (220 kW limit respected) |
| BESS throughput | 0.6 equivalent cycles |
| Energy cost at 0.318 €/kWh peak | 47.6 €/day |

## Model honesty

These are design-study models, not hardware validation. The converters are
averaged or closed-form (no switching-level simulation), the battery is a
lumped Rint model with a single thermal node, the PV model is the standard
three-point approximation, and the OCPP/ISO 15118 traffic is a scripted
session that exercises the state machine rather than a real stack against a
CSMS. Efficiency, PF and THD figures are the design targets the parameter set
was built around and are reproduced consistently by the code.

## License

MIT, see [LICENSE](LICENSE). Author: Iliass Kjaja, electrical engineering and automation student. This is a simulation and teaching project, not a certified engineering tool.
