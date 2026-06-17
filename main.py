#!/usr/bin/env python3
"""Download Artificial Analysis data and recreate Intelligence Breakdown charts."""

from pathlib import Path

from aiiq.download import download_intelligence_data
from aiiq.plot import recreate_charts

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "models.json"
OUTPUT_DIR = ROOT / "output"


def main() -> None:
    print("Downloading evaluation data from artificialanalysis.ai...")
    payload = download_intelligence_data(DATA_PATH)
    print(f"Saved {len(payload['models'])} models to {DATA_PATH}")

    print("Recreating Intelligence Breakdown charts...")
    combined_path = recreate_charts(DATA_PATH, OUTPUT_DIR)
    print(f"Saved combined chart to {combined_path}")
    print(f"Individual evaluation charts saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()