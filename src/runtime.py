"""Пути к весам и настройкам относительно исходников."""

from pathlib import Path


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
