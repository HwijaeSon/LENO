"""Train E3 LENO on the mixed OpenFWI dataset."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.training import main
from E3.model import LENO

if __name__ == "__main__":
    main("E3", LENO)
