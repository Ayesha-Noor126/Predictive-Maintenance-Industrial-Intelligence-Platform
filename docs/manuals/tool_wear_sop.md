# TOOL MANAGEMENT STANDARD OPERATING PROCEDURE (TM-SOP-001)

## Section 4.2: Tool Wear Monitoring & Replacement Protocol

### 1. Purpose & Scope
This Standard Operating Procedure defines operational thresholds, inspection routines, and replacement procedures for milling and turning cutting tools across manufacturing lines L, M, and H.

### 2. Operational Thresholds
- **Normal Operating Range:** 0 to 180 minutes cumulative tool contact time.
- **Inspection Threshold:** 180 minutes cumulative tool wear (`tool_wear_min >= 180`).
- **Maximum Allowable Wear Limit:** 200 minutes (`tool_wear_min >= 200`).
- **Failure Classification:** Tool Wear Failure (TWF).

### 3. Immediate Actions upon TWF Alert
1. **Machine Interruption:** Safely complete the current cutting pass and halt feed. Do not start a new machining cycle with `tool_wear_min >= 200`.
2. **Physical Tool Inspection:**
   - Remove tool assembly and inspect insert edges under 10x magnification.
   - Inspect for micro-chipping, flank wear, crater wear, or thermal flaking.
   - Measure tool run-out using a dial test indicator on the tool holder taper.
3. **Spindle Collet & Holder Inspection:**
   - Inspect spindle taper for fretting, debris, or scoring caused by excessive tool vibration.
   - Clean holder bore with degreaser and lint-free wipes.

### 4. Replacement & Break-in Procedure
1. Mount a calibrated replacement insert/tool assembly using calibrated torque wrench to manufacturer torque specification.
2. Reset `tool_wear_min` counter in the machine CNC controller and CMMS.
3. Execute a **5-minute break-in cycle** at 70% programmed feed rate on non-critical workpiece or test stock.
4. Verify surface finish roughness ($Ra$) meets specification before resuming full-rate automated production.
5. Log the replacement in the CMMS under Work Order Type: `Planned Replacement - TWF`.
