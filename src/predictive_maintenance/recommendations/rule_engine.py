"""Deterministic rule-based maintenance recommendation engine.

Maps failure modes (Phase 1 FailureMode enum) and risk levels to concrete,
actionable maintenance tasks. This is always executed locally — it never
calls any external service and therefore cannot fail due to AWS issues.

Design principles:
  - Pure functions: same inputs → same outputs, no side-effects.
  - Each failure mode has its own independent action list.
  - Risk level (LOW / MEDIUM / HIGH) gates urgency and escalation.
  - The Recommendation schema (Phase 1) keeps rule_based_actions separate
    from llm_explanation so the two sources of guidance are never confused.
"""

from __future__ import annotations

from predictive_maintenance.schemas.prediction_schema import FailureMode, RiskLevel

# ---------------------------------------------------------------------------
# Action catalogs per failure mode
# ---------------------------------------------------------------------------

_TWF_ACTIONS: dict[RiskLevel, list[str]] = {
    RiskLevel.LOW: [
        "Log current tool wear reading; schedule inspection at next planned maintenance window.",
        "Verify tool wear sensor calibration is current.",
    ],
    RiskLevel.MEDIUM: [
        "Inspect cutting tool for visible wear, chipping, or coating degradation.",
        "Pre-stage replacement tool on the production floor.",
        "Reduce feed rate by 10–15 % until tool is inspected.",
        "Confirm tool wear sensor reading against manual measurement.",
    ],
    RiskLevel.HIGH: [
        "IMMEDIATE: Stop machine and replace cutting tool — tool wear limit exceeded.",
        "Inspect spindle and tool holder for secondary damage caused by worn tool.",
        "Document root-cause: planned replacement interval vs. actual wear rate.",
        "Review tool life specification with tooling supplier if wear was premature.",
        "Do not resume production until tool change is logged and verified.",
    ],
}

_HDF_ACTIONS: dict[RiskLevel, list[str]] = {
    RiskLevel.LOW: [
        "Monitor air-to-process temperature differential at next scheduled check.",
        "Verify coolant flow rate is within specification.",
    ],
    RiskLevel.MEDIUM: [
        "Inspect coolant lines and heat-exchanger for blockage or fouling.",
        "Check lubrication system: inadequate lubrication reduces heat dissipation.",
        "Reduce spindle speed by 5–10 % to lower heat generation.",
        "Verify ambient temperature in machine enclosure is within operating limits.",
    ],
    RiskLevel.HIGH: [
        "IMMEDIATE: Halt machine — heat dissipation failure risk; thermal runaway possible.",
        "Inspect and flush coolant system; replace coolant if degraded.",
        "Check all cooling fans, heat sinks, and thermal pads for failure.",
        "Do not restart until temperature differential returns to > 8.6 K at operating speed.",
        "Escalate to maintenance engineer; log event in CMMS.",
    ],
}

_PWF_ACTIONS: dict[RiskLevel, list[str]] = {
    RiskLevel.LOW: [
        "Review recent power consumption trend; flag for next preventive maintenance.",
        "Verify drive and motor efficiency at next service interval.",
    ],
    RiskLevel.MEDIUM: [
        "Inspect power delivery chain: drive, cables, connectors, motor terminals.",
        "Check for unusual load conditions causing over- or under-power.",
        "Review torque and speed set-points against workpiece material spec.",
        "Log power readings for trend analysis over the next 24 hours.",
    ],
    RiskLevel.HIGH: [
        "IMMEDIATE: Isolate machine from power — mechanical power outside safe operating band.",
        "Inspect motor windings, brushes (if applicable), and drive inverter.",
        "Check for mechanical binding or overloading of the drive train.",
        "Verify power supply voltage and phase balance.",
        "Engage electrical maintenance team before restart.",
    ],
}

_OSF_ACTIONS: dict[RiskLevel, list[str]] = {
    RiskLevel.LOW: [
        "Monitor torque × tool_wear product; flag if trend continues upward.",
        "Verify cutting parameters match approved process sheet.",
    ],
    RiskLevel.MEDIUM: [
        "Reduce torque set-point or feed rate to bring overstrain factor below threshold.",
        "Inspect spindle bearings for excessive play or vibration signature.",
        "Review workpiece fixturing — improper clamping increases bending loads.",
        "Check tool condition; a worn tool increases cutting forces.",
    ],
    RiskLevel.HIGH: [
        "IMMEDIATE: Stop machine — overstrain factor exceeds safe limit; spindle or tool breakage imminent.",
        "Inspect spindle, collet, and tool holder for damage.",
        "Review and correct machining parameters before restart.",
        "Inspect machine structure for cracks or deformation under repeated overstrain.",
        "Escalate to process engineer to revise cutting program.",
    ],
}

_RNF_ACTIONS: dict[RiskLevel, list[str]] = {
    RiskLevel.LOW: [
        "No specific failure mode identified; continue standard monitoring cadence.",
        "Review recent maintenance log for any unresolved anomalies.",
    ],
    RiskLevel.MEDIUM: [
        "Conduct visual inspection of all accessible machine components.",
        "Review sensor data history for intermittent anomalies.",
        "Verify all safety interlocks are functioning correctly.",
    ],
    RiskLevel.HIGH: [
        "IMMEDIATE: Elevated failure probability with no clear pattern — treat as unknown-cause alert.",
        "Conduct full machine inspection: mechanical, electrical, and control systems.",
        "Collect vibration signature and compare against machine baseline.",
        "Do not resume production until root cause is identified or risk is ruled out.",
        "Escalate to senior maintenance technician for unstructured fault diagnosis.",
    ],
}

_NO_FAILURE_ACTIONS: dict[RiskLevel, list[str]] = {
    RiskLevel.LOW: [
        "Machine operating within normal parameters.",
        "Continue standard preventive maintenance schedule.",
    ],
    RiskLevel.MEDIUM: [
        "No specific failure mode flagged, but risk is elevated.",
        "Inspect machine at the next convenient break in production.",
        "Verify all sensor readings are within calibrated range.",
    ],
    RiskLevel.HIGH: [
        "High failure probability detected without a matched failure mode.",
        "Treat as RNF (Random Failure) — halt and conduct full inspection.",
        "Escalate immediately to maintenance team.",
    ],
}

_MODE_CATALOG: dict[FailureMode, dict[RiskLevel, list[str]]] = {
    FailureMode.TWF: _TWF_ACTIONS,
    FailureMode.HDF: _HDF_ACTIONS,
    FailureMode.PWF: _PWF_ACTIONS,
    FailureMode.OSF: _OSF_ACTIONS,
    FailureMode.RNF: _RNF_ACTIONS,
}

# ---------------------------------------------------------------------------
# Urgency prefix injected at the top of the combined action list
# ---------------------------------------------------------------------------
_URGENCY_HEADER: dict[RiskLevel, str] = {
    RiskLevel.LOW: "LOW RISK — schedule during next planned maintenance window.",
    RiskLevel.MEDIUM: "MEDIUM RISK — inspect within 24 hours; monitor closely.",
    RiskLevel.HIGH: "HIGH RISK — immediate attention required; consider production halt.",
}


def get_rule_based_actions(
    failure_modes: list[FailureMode],
    risk_level: RiskLevel,
) -> list[str]:
    """Return ordered, deduplicated action list for the given failure modes and risk.

    Parameters
    ----------
    failure_modes:
        Failure modes identified by ``identify_possible_failure_modes`` in Phase 5.
        May be empty (no specific mode identified).
    risk_level:
        RiskLevel classification from the prediction service.

    Returns
    -------
    list[str]
        Ordered list of maintenance actions. Always starts with an urgency header.
        Never empty — returns generic guidance when no failure mode is detected.
    """
    actions: list[str] = [_URGENCY_HEADER[risk_level]]
    seen: set[str] = {actions[0]}

    if not failure_modes:
        for action in _NO_FAILURE_ACTIONS[risk_level]:
            if action not in seen:
                actions.append(action)
                seen.add(action)
        return actions

    for mode in failure_modes:
        mode_actions = _MODE_CATALOG.get(mode, {}).get(risk_level, [])
        for action in mode_actions:
            if action not in seen:
                actions.append(action)
                seen.add(action)

    return actions
