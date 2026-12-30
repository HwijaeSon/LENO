"""Evaluate an E2 checkpoint and optionally visualize a source configuration."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluation import main
from E2.model import LENO

if __name__ == "__main__":
    main("E2", LENO)
