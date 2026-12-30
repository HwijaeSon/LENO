"""Evaluate an E3 checkpoint and optionally visualize an OpenFWI example."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.evaluation import main
from E3.model import LENO

if __name__ == "__main__":
    main("E3", LENO)
