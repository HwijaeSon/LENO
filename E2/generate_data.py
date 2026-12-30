#!/usr/bin/env python3
"""Generate E2 data with sample-dependent two-region speeds."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data import add_generation_arguments, generate_synthetic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_generation_arguments(parser)
    parser.add_argument("--geometry", choices=("points", "curves"), required=True)
    generate_synthetic(parser.parse_args(), "E2")


if __name__ == "__main__":
    main()
