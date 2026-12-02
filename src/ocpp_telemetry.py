"""OCPP 1.6J / 2.0.1 session state machine with ISO 15118 Plug & Charge logs.

The module models what a CCS2 charge point actually does when a car arrives:
the ISO 15118-2 DC handshake (TLS, session setup, PnC authorization, cable
check, pre-charge, current demand) runs on the vehicle link while OCPP frames
run to the CSMS. Every transition is validated against the state graph and
recorded, so the log doubles as the basis for the sequence diagram figure.

References: OCPP 1.6 Part 1/2 (JSON), OCPP 2.0.1 Part 1/2, ISO 15118-2/-20.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum


class ChargePointState(str, Enum):
    AVAILABLE = "Available"
    PREPARING = "Preparing"
    CHARGING = "Charging"
    V2G_DISCHARGING = "V2G_Discharging"
    SUSPENDED_EV = "SuspendedEV"
    FINISHING = "Finishing"
    FAULTED = "Faulted"


#: legal transitions of the connector state machine
TRANSITIONS: dict[ChargePointState, set[ChargePointState]] = {
    ChargePointState.AVAILABLE: {ChargePointState.PREPARING, ChargePointState.FAULTED},
    ChargePointState.PREPARING: {
        ChargePointState.CHARGING,
        ChargePointState.FAULTED,
        ChargePointState.AVAILABLE,
    },
    ChargePointState.CHARGING: {
        ChargePointState.V2G_DISCHARGING,
        ChargePointState.SUSPENDED_EV,
        ChargePointState.FINISHING,
        ChargePointState.FAULTED,
    },
    ChargePointState.V2G_DISCHARGING: {
        ChargePointState.CHARGING,
        ChargePointState.FINISHING,
        ChargePointState.FAULTED,
    },
    ChargePointState.SUSPENDED_EV: {
        ChargePointState.CHARGING,
        ChargePointState.FINISHING,
        ChargePointState.FAULTED,
    },
    ChargePointState.FINISHING: {ChargePointState.AVAILABLE, ChargePointState.FAULTED},
    ChargePointState.FAULTED: {ChargePointState.AVAILABLE},
}


class OCPPVersion(str, Enum):
    V16J = "1.6J"
    V201 = "2.0.1"


@dataclass
class OCPPFrame:
    """One OCPP-J frame: CALL [2], CALLRESULT [3] or CALLERROR [4]."""

    action: str
    payload: dict
    version: OCPPVersion = OCPPVersion.V201
    message_id: str = "msg-1"
    kind: str = "CALL"          # CALL | CALLRESULT | CALLERROR

    _TYPE = {"CALL": 2, "CALLRESULT": 3, "CALLERROR": 4}

    def as_list(self) -> list:
        if self.kind == "CALLERROR":
            return [4, self.message_id, self.payload.get("code", "GenericError"),
                    self.payload.get("description", ""), self.payload.get("details", {})]
        return [self._TYPE[self.kind], self.message_id, self.action, self.payload]

    def to_json(self) -> str:
        return json.dumps(self.as_list(), separators=(",", ":"))

    def result(self, payload: dict) -> "OCPPFrame":
        return OCPPFrame(self.action, payload, self.version, self.message_id, "CALLRESULT")


@dataclass
class SessionEvent:
    t_s: float
    source: str
    target: str
    protocol: str
    message: str
    detail: str = ""
    state: str = ""


@dataclass
class SessionRecorder:
    events: list[SessionEvent] = field(default_factory=list)

    def log(self, t_s: float, source: str, target: str, protocol: str,
            message: str, detail: str = "", state: str = "") -> None:
        self.events.append(SessionEvent(t_s, source, target, protocol, message, detail, state))

    def to_rows(self) -> list[dict]:
        return [
            {
                "t_s": e.t_s,
                "source": e.source,
                "target": e.target,
                "protocol": e.protocol,
                "message": e.message,
                "detail": e.detail,
                "state": e.state,
            }
            for e in sorted(self.events, key=lambda e: e.t_s)
        ]

    def summary(self) -> dict[str, int]:
        return {
            "iso15118_messages": sum(e.protocol.startswith("ISO") for e in self.events),
            "ocpp_frames": sum(e.protocol.startswith("OCPP") for e in self.events),
            "total": len(self.events),
        }


class ChargePointSession:
    """A complete CCS2 DC session: PnC handshake, OCPP traffic, V2G leg."""

    def __init__(
        self,
        version: OCPPVersion = OCPPVersion.V201,
        cp_id: str = "FR-EVSE-01",
        connector_id: int = 1,
        recorder: SessionRecorder | None = None,
    ) -> None:
        self.version = version
        self.cp_id = cp_id
        self.connector_id = connector_id
        self.recorder = recorder or SessionRecorder()
        self.state = ChargePointState.AVAILABLE
        self.transaction_id = 0
        self._msg = 0
        self.frames: list[OCPPFrame] = []

    # -- state machine ---------------------------------------------------
    def transition(self, new_state: ChargePointState, t_s: float, reason: str) -> None:
        if new_state not in TRANSITIONS[self.state]:
            raise ValueError(f"illegal transition {self.state.value} -> {new_state.value}")
        old = self.state
        self.state = new_state
        self.recorder.log(t_s, "EVSE", "CSMS", "state", f"{old.value} -> {new_state.value}",
                          reason, new_state.value)

    def fault(self, t_s: float, code: str, description: str) -> None:
        self.state = ChargePointState.FAULTED
        self.recorder.log(t_s, "EVSE", "CSMS", "OCPP", "StatusNotification",
                          f"Faulted, errorCode={code}: {description}", self.state.value)

    # -- helpers ---------------------------------------------------------
    def _next_id(self) -> str:
        self._msg += 1
        return f"{self.cp_id}-{self._msg:04d}"

    def _ocpp(self, t_s: float, source: str, target: str, action: str,
              payload: dict, detail: str = "") -> OCPPFrame:
        frame = OCPPFrame(action, payload, self.version, self._next_id())
        self.frames.append(frame)
        self.recorder.log(t_s, source, target, f"OCPP {self.version.value}", action,
                          detail or json.dumps(payload, separators=(",", ":"))[:110],
                          self.state.value)
        return frame

    def _iso(self, t_s: float, source: str, target: str, message: str, detail: str = "") -> None:
        self.recorder.log(t_s, source, target, "ISO 15118-2", message, detail, self.state.value)

    # -- the session -----------------------------------------------------
    def run_dc_session(self, v2g: bool = True) -> list[SessionEvent]:
        """Script a plausible 62-minute DC session with a V2G leg."""
        r = self.recorder

        # 0 s - boot and availability
        self._ocpp(0.0, "EVSE", "CSMS", "BootNotification",
                   {"chargePointModel": "HPC-150-DC", "chargePointVendor": "EVSE-Core",
                    "firmwareVersion": "3.4.1"})
        self._ocpp(0.6, "EVSE", "CSMS", "StatusNotification",
                   {"connectorId": self.connector_id, "errorCode": "NoError",
                    "status": "Available"})

        # 4 s - vehicle plugs in
        self.transition(ChargePointState.PREPARING, 4.0, "connector locked, CP pilot state B")
        t = 4.2
        self._iso(t, "EVCC", "SECC", "TLS handshake", "TLS 1.3, TLS_AES_256_GCM_SHA384")
        self._iso(t + 0.4, "EVCC", "SECC", "supportedAppProtocolReq", "ISO15118-2, DC, PnC=1")
        self._iso(t + 0.8, "SECC", "EVCC", "sessionSetupRes", "SessionID 0x7F3A2C, EVCCID DE-ABCD1234")
        self._iso(t + 1.2, "EVCC", "SECC", "serviceDiscoveryReq", "ServiceCategory: DC")
        self._iso(t + 1.6, "SECC", "EVCC", "serviceDetailRes", "ServiceID 1, free (PnC certificate held)")
        self._iso(t + 2.0, "EVCC", "SECC", "paymentServiceSelectionReq", "SelectedPaymentOption: Contract")

        # Contract certificate: EMAID + OEM certificate
        self._iso(t + 2.4, "EVCC", "SECC", "authorizationReq",
                  "EMAID DE-ABC-E1234567, cert chain: OEM -> CPO -> V2G root")
        self._iso(t + 2.8, "SECC", "EVCC", "authorizationRes",
                  "eMAID authorized (PnC), contract valid until 2027-04-30")
        self._ocpp(t + 3.0, "EVSE", "CSMS", "TransactionEvent",
                   {"eventType": "Started", "triggerReason": "Authorized",
                    "idToken": {"idToken": "DE-ABC-E1234567", "type": "EMAID"},
                    "transactionInfo": {"transactionId": "TX-00041", "chargingState": "EVConnected"}},
                   "PnC authorization (contract certificate)")
        self.transaction_id = 41

        # Parameters, cable check, pre-charge
        self._iso(t + 3.4, "EVCC", "SECC", "chargeParameterDiscoveryReq",
                  "EVMaxVoltage 920 V, EVMaxCurrent 500 A, EVMaxPower 150 kW, target SoC 90 %")
        self._iso(t + 3.8, "SECC", "EVCC", "chargeParameterDiscoveryRes",
                  "EVSEPresentVoltage 800 V, EVSEMaxCurrent 350 A, V2G offered")
        self._iso(t + 4.2, "EVCC", "SECC", "cableCheckReq", "insulation test, R_iso > 5 MOhm")
        self._iso(t + 5.0, "SECC", "EVCC", "cableCheckRes", "OK")
        self._iso(t + 5.4, "EVCC", "SECC", "preChargeReq", "target 764.2 V, current 2 A")
        self._iso(t + 6.8, "SECC", "EVCC", "preChargeRes", "EVSEPresentVoltage 764.0 V, delta 0.2 V")
        self._iso(t + 7.0, "EVCC", "SECC", "powerDeliveryReq", "ChargeProgress: Start")
        self._iso(t + 7.4, "SECC", "EVCC", "powerDeliveryRes", "Ready to charge")

        self.transition(ChargePointState.CHARGING, 12.0, "contactor closed, 800 V bus coupled")
        self._ocpp(12.2, "EVSE", "CSMS", "TransactionEvent",
                   {"eventType": "Updated", "triggerReason": "ChargingStateChanged",
                    "transactionInfo": {"transactionId": "TX-00041", "chargingState": "Charging"}})

        # Current demand loop: 60 A ramps to 185 A, CC then CV
        demand = [(15.0, 60.0), (25.0, 150.0), (45.0, 185.0), (620.0, 185.0),
                  (1820.0, 185.0), (2420.0, 168.0), (3020.0, 120.0), (3420.0, 48.0)]
        for t_s, amps in demand:
            self._iso(t_s, "EVCC", "SECC", "currentDemandReq",
                      f"TargetCurrent {amps:.0f} A, TargetVoltage 892 V, SoC {min(22 + t_s / 60, 90):.0f} %")
            self._iso(t_s + 0.2, "SECC", "EVCC", "currentDemandRes",
                      f"EVSEPresentCurrent {amps:.0f} A, EVSEPresentVoltage 888 V")

        for minute in range(5, 62, 5):
            self._ocpp(minute * 60.0, "EVSE", "CSMS", "TransactionEvent",
                       {"eventType": "Updated", "triggerReason": "MeterValueClock",
                        "meterValue": [{"sampledValue": [
                            {"measurand": "Energy.Active.Import.Register", "value": f"{minute * 2.1:.2f}", "unit": "kWh"},
                            {"measurand": "Power.Active.Import", "value": "146.2", "unit": "kW"},
                        ]}]})

        # V2G leg: CSMS sets a discharge limit during the evening peak
        if v2g:
            self.transition(ChargePointState.V2G_DISCHARGING, 3720.0, "CSMS SetChargingProfile: V2G discharge 30 kW")
            self._ocpp(3720.5, "CSMS", "EVSE", "SetChargingProfile",
                       {"evseId": self.connector_id, "chargingProfile": {
                           "chargingProfilePurpose": "TxDefaultProfile",
                           "chargingSchedule": {"chargingRateUnit": "W",
                                                "chargingSchedulePeriod": [{"startPeriod": 0, "limit": -30000.0}]}}})
            self._iso(3722.0, "EVCC", "SECC", "currentDemandReq", "TargetCurrent -37 A (V2G)")
            self._iso(3722.2, "SECC", "EVCC", "currentDemandRes", "EVSEPresentCurrent -37 A, 812 V")
            self._ocpp(3723.0, "EVSE", "CSMS", "TransactionEvent",
                       {"eventType": "Updated", "triggerReason": "ChargingStateChanged",
                        "transactionInfo": {"transactionId": "TX-00041", "chargingState": "Discharging"}})

        # Stop, welding detection, session stop
        self.transition(ChargePointState.FINISHING, 3600.0 if not v2g else 4320.0, "target SoC reached")
        self._iso(4320.5, "EVCC", "SECC", "powerDeliveryReq", "ChargeProgress: Stop")
        self._iso(4321.0, "SECC", "EVCC", "powerDeliveryRes", "OK")
        self._iso(4322.0, "EVCC", "SECC", "weldingDetectionReq", "contactor weld check")
        self._iso(4322.5, "SECC", "EVCC", "weldingDetectionRes", "no weld, 0.3 V")
        self._iso(4323.0, "EVCC", "SECC", "sessionStopReq", "Terminate")
        self._ocpp(4324.0, "EVSE", "CSMS", "TransactionEvent",
                   {"eventType": "Ended", "triggerReason": "EVDisconnected",
                    "transactionInfo": {"transactionId": "TX-00041", "stoppedReason": "EVDisconnected"}})
        self.transition(ChargePointState.AVAILABLE, 4325.0, "cable released, connector available")
        self._ocpp(4325.5, "EVSE", "CSMS", "StatusNotification",
                   {"connectorId": self.connector_id, "errorCode": "NoError", "status": "Available"})
        return r.events

    def run_fault_demo(self) -> list[SessionEvent]:
        """Short run that trips the DC insulation monitor and clears the fault."""
        self.run_dc_session(v2g=False)
        self.fault(1200.0, "GroundFailure", "IMD: R_iso 380 kOhm < 500 kOhm threshold")
        self._ocpp(1202.0, "EVSE", "CSMS", "StatusNotification",
                   {"connectorId": self.connector_id, "errorCode": "GroundFailure",
                    "status": "Faulted"})
        self.state = ChargePointState.AVAILABLE
        self._ocpp(1260.0, "EVSE", "CSMS", "StatusNotification",
                   {"connectorId": self.connector_id, "errorCode": "NoError",
                    "status": "Available"}, "fault cleared after insulation re-test")
        return self.recorder.events


def demo_log(v2g: bool = True) -> "pd.DataFrame":
    """Convenience wrapper returning the demo session as a DataFrame."""
    import pandas as pd

    session = ChargePointSession()
    session.run_dc_session(v2g=v2g)
    return pd.DataFrame(session.recorder.to_rows())


if __name__ == "__main__":  # pragma: no cover
    s = ChargePointSession()
    s.run_dc_session()
    print(f"session states: {s.state.value}, events: {len(s.recorder.events)}")
    for f in s.frames[:4]:
        print(f.to_json())
