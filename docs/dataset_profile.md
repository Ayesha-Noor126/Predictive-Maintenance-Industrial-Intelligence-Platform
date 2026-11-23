# AI4I 2020 Dataset Profile

**Source:** `ai4i2020.csv`  
**Shape:** 10,000 rows × 14 columns  
**Null values:** 0  

## Columns and Data Types

| Column | Dtype |
|---|---|
| UDI | int64 |
| Product ID | str |
| Type | str |
| Air temperature [K] | float64 |
| Process temperature [K] | float64 |
| Rotational speed [rpm] | int64 |
| Torque [Nm] | float64 |
| Tool wear [min] | int64 |
| Machine failure | int64 |
| TWF | int64 |
| HDF | int64 |
| PWF | int64 |
| OSF | int64 |
| RNF | int64 |

## Descriptive Statistics (Numeric)

| Column | Min | 25% | Median | 75% | Max | Mean | Std |
|---|---|---|---|---|---|---|---|
| UDI | 1.00 | 2500.75 | 5000.50 | 7500.25 | 10000.00 | 5000.50 | 2886.90 |
| Air temperature [K] | 295.30 | 298.30 | 300.10 | 301.50 | 304.50 | 300.00 | 2.00 |
| Process temperature [K] | 305.70 | 308.80 | 310.10 | 311.10 | 313.80 | 310.01 | 1.48 |
| Rotational speed [rpm] | 1168.00 | 1423.00 | 1503.00 | 1612.00 | 2886.00 | 1538.78 | 179.28 |
| Torque [Nm] | 3.80 | 33.20 | 40.10 | 46.80 | 76.60 | 39.99 | 9.97 |
| Tool wear [min] | 0.00 | 53.00 | 108.00 | 162.00 | 253.00 | 107.95 | 63.65 |
| Machine failure | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.03 | 0.18 |
| TWF | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.07 |
| HDF | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.01 | 0.11 |
| PWF | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.01 | 0.10 |
| OSF | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.01 | 0.10 |
| RNF | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | 0.04 |

## Categorical: Type Distribution

| Type | Count | Percentage |
|---|---|---|
| L | 6,000 | 60.0% |
| M | 2,997 | 30.0% |
| H | 1,003 | 10.0% |

## Target: Machine Failure Distribution

| Machine failure | Count | Percentage |
|---|---|---|
| 0 | 9,661 | 96.6% |
| 1 | 339 | 3.4% |

## Failure Mode Counts

| Mode | Count |
|---|---|
| TWF | 46 |
| HDF | 115 |
| PWF | 95 |
| OSF | 98 |
| RNF | 19 |

## Schema Range Compatibility

| Column | AI4I Min | AI4I Max | Schema Min | Schema Max | Fits? |
|---|---|---|---|---|---|
| Air temperature [K] | 295.3 | 304.5 | 250.0 | 350.0 | ✅ |
| Process temperature [K] | 305.7 | 313.8 | 250.0 | 400.0 | ✅ |
| Rotational speed [rpm] | 1168 | 2886 | 0.0 | 5000.0 | ✅ |
| Torque [Nm] | 3.8 | 76.6 | 0.0 | 200.0 | ✅ |
| Tool wear [min] | 0 | 253 | 0.0 | 500.0 | ✅ |

## Cross-Field Constraint: Process Temp ≥ Air Temp

Violations: **0** out of 10,000 rows ✅

## Product ID Uniqueness

Unique Product IDs: **10,000** out of 10,000 rows

## Summary

All values fit within Phase 1 schema ranges and satisfy the cross-field constraint. **No schema adjustments are needed.**
