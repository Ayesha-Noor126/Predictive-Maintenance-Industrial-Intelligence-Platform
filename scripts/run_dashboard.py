#!/usr/bin/env python3
"""Run the interactive Industrial SCADA & Predictive Intelligence Dashboard.

Usage::

    # Launch dashboard on default port (http://localhost:8000)
    python scripts/run_dashboard.py

    # Launch on custom host/port
    python scripts/run_dashboard.py --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Aerodyne Industrial SCADA Control Console")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable hot reload for development")

    args = parser.parse_args()

    print("=" * 80)
    print("  🚀 AERODYNE INDUSTRIAL PREDICTIVE INTELLIGENCE CONSOLE")
    print("=" * 80)
    print(f"  Access the SCADA Control Dashboard at:  http://{args.host}:{args.port}/")
    print(f"  Interactive OpenAPI / Swagger Docs at: http://{args.host}:{args.port}/docs")
    print("=" * 80)
    print("  Press Ctrl+C to stop the dashboard server.")
    print("=" * 80)

    uvicorn.run(
        "predictive_maintenance.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
