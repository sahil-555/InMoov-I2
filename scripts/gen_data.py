"""Generate the synthetic grasp+vision dataset (sim data engine).
    python scripts/gen_data.py --n 20 --out data/synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inmoov_grasp.sim.dataset import generate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--physics", action="store_true",
                    help="label with the real dynamic grasp (close-lift-shake-retain)")
    args = ap.parse_args()
    n = generate(args.n, args.out, args.seed, physics=args.physics)
    print(f"generated {n} {'physics' if args.physics else 'analytic'}-labeled samples -> {args.out}")
    print("GEN_DATA_OK")


if __name__ == "__main__":
    main()
