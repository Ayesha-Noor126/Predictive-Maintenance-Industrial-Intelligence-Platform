# GENERAL FAULT DIAGNOSIS PROCEDURE (GFD-001)

## Level 2 Unclassified & Random Failure (RNF) Diagnosis

### 1. Purpose & Scope
Provides guidance when machine failure risk is predicted as HIGH or MEDIUM without matching known physical signatures (Tool Wear, Thermal, Power, or Overstrain).

### 2. Diagnosis Workflow
When high failure probability is detected with no specific mode triggered:
1. **Vibration Analysis:**
   - Collect tri-axial accelerometer spectrum on spindle nose and drive housing.
   - Compare peaks against ISO 10816 baseline vibrations for Class II industrial machines.
2. **Electrical Diagnostics:**
   - Check insulation resistance (Megger test) between motor phases and earth ground.
   - Check encoder signal cleanliness and cable shielding for electrical noise.
3. **Lubrication & Tribology:**
   - Check centralized lubrication reservoir level, pump cycle timer, and line pressure.
   - Take an oil sample from the main gearbox for particulate analysis.
4. **Safety Interlock & Sensor Calibration:**
   - Verify calibration of thermocouple and load cell sensors.
   - Check emergency stop circuits and door interlock switches.
