"""Locations shared by the exploratory curvature scripts."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "curvature"
RESULTS.mkdir(parents=True, exist_ok=True)
