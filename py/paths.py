"""Пути к локальным снимкам, исследованиям и журналам."""
import os
from pathlib import Path


ROOT = Path(os.environ.get('TRADING_V2_ROOT', Path(__file__).resolve().parents[1])).resolve()
ARTIFACTS_DIR = ROOT / 'artifacts'
ACTIVE_DATASET = ARTIFACTS_DIR / 'data' / 'data_v2.h5'
RUNS_DIR = ARTIFACTS_DIR / 'runs'
RESEARCH_DIR = ARTIFACTS_DIR / 'research'
STUDIES_DIR = ARTIFACTS_DIR / 'studies'
