#!/usr/bin/env python3
"""Profile the AI4I 2020 dataset and verify compatibility with the Phase 1 schema.

Outputs both to the console and to ``docs/dataset_profile.md``.

Usage::

    python scripts/profile_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Ensure src/ is importable when the script is run directly.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from predictive_maintenance.schemas.sensor_schema import (  # noqa: E402
    AIR_TEMP_K_RANGE,
    PROCESS_TEMP_K_RANGE,
    ROTATIONAL_SPEED_RPM_RANGE,
    TORQUE_NM_RANGE,
    TOOL_WEAR_MIN_RANGE,
)

# Map AI4I column names to the schema range constants.
_SCHEMA_RANGES: dict[str, tuple[float, float]] = {
    "Air temperature [K]": AIR_TEMP_K_RANGE,
    "Process temperature [K]": PROCESS_TEMP_K_RANGE,
    "Rotational speed [rpm]": ROTATIONAL_SPEED_RPM_RANGE,
    "Torque [Nm]": TORQUE_NM_RANGE,
    "Tool wear [min]": TOOL_WEAR_MIN_RANGE,
}


def profile(csv_path: Path) -> str:
    """Generate a Markdown profiling report and return it as a string."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    lines: list[str] = [
        "# AI4I 2020 Dataset Profile",
        "",
        f"**Source:** `{csv_path.name}`  ",
        f"**Shape:** {df.shape[0]:,} rows × {df.shape[1]} columns  ",
        f"**Null values:** {int(df.isnull().sum().sum())}  ",
        "",
    ]

    # -- Columns and dtypes ------------------------------------------------ #
    lines += ["## Columns and Data Types", "", "| Column | Dtype |", "|---|---|"]
    for col in df.columns:
        lines.append(f"| {col} | {df[col].dtype} |")
    lines.append("")

    # -- Descriptive statistics -------------------------------------------- #
    desc = df.describe().T
    lines += [
        "## Descriptive Statistics (Numeric)",
        "",
        "| Column | Min | 25% | Median | 75% | Max | Mean | Std |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for col in desc.index:
        r = desc.loc[col]
        lines.append(
            f"| {col} | {r['min']:.2f} | {r['25%']:.2f} | {r['50%']:.2f} | "
            f"{r['75%']:.2f} | {r['max']:.2f} | {r['mean']:.2f} | {r['std']:.2f} |"
        )
    lines.append("")

    # -- Type distribution ------------------------------------------------- #
    lines += [
        "## Categorical: Type Distribution",
        "",
        "| Type | Count | Percentage |",
        "|---|---|---|",
    ]
    for t, count in df["Type"].value_counts().items():
        lines.append(f"| {t} | {count:,} | {count / len(df) * 100:.1f}% |")
    lines.append("")

    # -- Class balance ----------------------------------------------------- #
    lines += [
        "## Target: Machine Failure Distribution",
        "",
        "| Machine failure | Count | Percentage |",
        "|---|---|---|",
    ]
    for val, count in df["Machine failure"].value_counts().sort_index().items():
        lines.append(f"| {val} | {count:,} | {count / len(df) * 100:.1f}% |")
    lines.append("")

    # -- Failure-mode counts ----------------------------------------------- #
    lines += ["## Failure Mode Counts", "", "| Mode | Count |", "|---|---|"]
    for col in ["TWF", "HDF", "PWF", "OSF", "RNF"]:
        lines.append(f"| {col} | {int(df[col].sum())} |")
    lines.append("")

    # -- Schema range compatibility ---------------------------------------- #
    lines += [
        "## Schema Range Compatibility",
        "",
        "| Column | AI4I Min | AI4I Max | Schema Min | Schema Max | Fits? |",
        "|---|---|---|---|---|---|",
    ]
    all_fit = True
    for col, (lo, hi) in _SCHEMA_RANGES.items():
        actual_min, actual_max = df[col].min(), df[col].max()
        fits = actual_min >= lo and actual_max <= hi
        all_fit = all_fit and fits
        lines.append(
            f"| {col} | {actual_min} | {actual_max} | {lo} | {hi} | "
            f"{'✅' if fits else '❌'} |"
        )
    lines.append("")

    # -- Cross-field constraint -------------------------------------------- #
    violations = int((df["Process temperature [K]"] < df["Air temperature [K]"]).sum())
    status = "✅" if violations == 0 else "❌"
    lines += [
        "## Cross-Field Constraint: Process Temp ≥ Air Temp",
        "",
        f"Violations: **{violations}** out of {len(df):,} rows {status}",
        "",
    ]

    # -- Product ID uniqueness --------------------------------------------- #
    unique_ids = df["Product ID"].nunique()
    lines += [
        "## Product ID Uniqueness",
        "",
        f"Unique Product IDs: **{unique_ids:,}** out of {len(df):,} rows",
    ]
    if unique_ids < len(df):
        lines.append(
            f"  ⚠️ {len(df) - unique_ids:,} duplicate Product IDs exist "
            "(OK — multiple readings from the same machine are expected)."
        )
    lines.append("")

    # -- Summary ----------------------------------------------------------- #
    lines += ["## Summary", ""]
    if all_fit and violations == 0:
        lines.append(
            "All values fit within Phase 1 schema ranges and satisfy the "
            "cross-field constraint. **No schema adjustments are needed.**"
        )
    else:
        if not all_fit:
            lines.append("⚠️ Some values exceed schema ranges — adjustments may be needed.")
        if violations > 0:
            lines.append(f"⚠️ {violations} rows violate the process_temp ≥ air_temp constraint.")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    csv_path = _PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found", file=sys.stderr)
        sys.exit(1)

    report = profile(csv_path)
    print(report)

    docs_dir = _PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    out = docs_dir / "dataset_profile.md"
    out.write_text(report, encoding="utf-8")
    print(f"\n--- Profile saved to {out} ---")
