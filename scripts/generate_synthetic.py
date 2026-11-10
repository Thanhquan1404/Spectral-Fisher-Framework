#!/usr/bin/env python3
"""
CLI entry point to generate the 4 synthetic outlier scenarios.
Usage:
    python scripts/generate_synthetic.py --datasets 14_glass 15_Hepatitis
    python scripts/generate_synthetic.py --scenarios cluster local
    python scripts/generate_synthetic.py --all
"""
from __future__ import annotations

import argparse
from utils.logger import setup_logger
from synthetic.generator import SyntheticDataGenerator, SCENARIO_DIRS


def main():
    parser = argparse.ArgumentParser(description="Generate 4 Synthetic Outlier Scenarios")
    parser.add_argument("--datasets", nargs="+", default=None, help="Names of specific source datasets")
    parser.add_argument("--scenarios", nargs="+", default=None, choices=list(SCENARIO_DIRS.keys()), help="Scenarios to generate")
    parser.add_argument("--all", action="store_true", help="Generate all datasets across all scenarios")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="data/Synthetic_datasets", help="Target output base directory")
    args = parser.parse_args()

    setup_logger(name="SFF_OD")
    generator = SyntheticDataGenerator(output_base_dir=args.output_dir, seed=args.seed)

    if args.datasets:
        for ds in args.datasets:
            generator.generate_single_dataset(ds, scenarios=args.scenarios)
    else:
        # Default or --all
        generator.generate_all(scenarios=args.scenarios)


if __name__ == "__main__":
    main()
