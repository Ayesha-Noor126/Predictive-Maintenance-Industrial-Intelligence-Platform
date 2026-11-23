#!/usr/bin/env python3
"""Run the FastAPI Prediction Service via Uvicorn.

Usage::

    python scripts/run_prediction_service.py --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Predictive Maintenance FastAPI Service")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host IP to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code change")

    args = parser.parse_args()

    print(f"Starting Prediction Service on http://{args.host}:{args.port}")
    print(f"Interactive API Docs available at: http://{args.host}:{args.port}/docs")
    uvicorn.run(
        "predictive_maintenance.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
