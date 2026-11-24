# PROCESS ENGINEERING STANDARD (PS-012)

## Section 5: Overstrain Failure (OSF) Prevention

### 1. Purpose & Scope
Specifies operational limits and tool-wear/torque interactions to prevent mechanical overstrain, shaft fracture, and spindle deformation.

### 2. Failure Mechanism & Mathematical Threshold
Overstrain occurs when high cutting torque coincides with high cumulative tool wear. A dull cutting edge creates excessive thrust and radial forces:
$$\text{Overstrain Factor} = \text{tool\_wear\_min} \cdot \text{torque\_nm}$$
- **Safe Limit:** $\le 11,000\text{ Nm}\cdot\text{min}$.
- **Critical Threshold:** $> 11,000\text{ Nm}\cdot\text{min}$.
- **Failure Classification:** Overstrain Failure (OSF).

### 3. Immediate Response Protocol
1. **Reduce Feed Rate & Depth of Cut:**
   - If alert is triggered during a cycle, immediately override feed rate to 75% via the CNC control panel.
2. **Tool Replacement:**
   - Replacing the cutting tool directly reduces the friction coefficient and reduces required torque by 25–40%.
3. **Structural & Fixture Integrity Check:**
   - Inspect part clamping fixture and hydraulic pressure gauges.
   - Inspect spindle bearings for axial play using a dial indicator.
4. **NC Program Review:**
   - If overstrain recurs across multiple workpieces with fresh tools, consult the process engineer to revise step-over and feed rates for the workpiece material hardness.
