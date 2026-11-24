# DRIVE AND MOTOR MAINTENANCE MANUAL (DMM-003)

## Section 3: Power Transmission & Drive Anomalies

### 1. Purpose & Scope
Addresses electrical and mechanical power delivery anomalies within the main drive assembly, spindle motor, and inverter unit.

### 2. Operational Power Band
Mechanical power in watts is calculated as:
$$P_{\text{mech}} = \frac{2 \pi \cdot N \cdot \tau}{60} = \tau \cdot \omega$$
where $N$ is rotational speed in RPM and $\tau$ is torque in Nm.
- **Normal Operating Band:** $3,500\text{ W} \le P_{\text{mech}} \le 9,000\text{ W}$.
- **Under-Power Anomaly:** $P_{\text{mech}} < 3,500\text{ W}$ during cutting engagement (indicates loss of cutting resistance, drive slippage, belt failure, or tool fracture).
- **Over-Power Anomaly:** $P_{\text{mech}} > 9,000\text{ W}$ (indicates mechanical binding, spindle bearing seizure, severe tool dulling, or workpiece collision).
- **Failure Classification:** Power Failure (PWF).

### 3. Inspection & Troubleshooting Procedures
1. **Under-Power Diagnosis ($P_{\text{mech}} < 3500\text{ W}$):**
   - Verify tool engagement: inspect if workpiece was ejected or tool fractured.
   - Inspect timing belts and drive couplings for tension loss or mechanical shear.
   - Check motor current draw on drive display against motor nameplate full-load amps.
2. **Over-Power Diagnosis ($P_{\text{mech}} > 9000\text{ W}$):**
   - Immediately disengage spindle drive.
   - Check drive inverter fault log for overcurrent (OC) or overload (OL) codes.
   - Manually rotate spindle by hand with power locked out (LOTO) to check for binding or bearing resistance.
   - Verify three-phase supply line voltages (phase imbalance must not exceed 2.0%).
