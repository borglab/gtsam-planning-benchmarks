"""Transfer the vanilla MPPI temperature to the nine cart-pole MPPI variants.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import save
from studies.cart_pole import PROFILES
from studies.cart_pole_planners import evaluate, movies

VARIANTS = (
    "SmoothMPPI",
    "TubeMPPI",
    "RobustMPPI",
    "Primitives",
    "EliteMPPI",
    "ColoredMPPI",
    "NLN-MPPI",
    "PiecewiseMPPI",
    "TsallisMPPI",
)


def run(directory, workers):
    studies = directory / "studies"
    baseline = json.loads((studies / "cart_pole_planners.json").read_text())
    temperature = json.loads((studies / "mppi_temperature.json").read_text())
    beta = temperature["colder"]
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if cfg["seconds"] != 20 or cfg["decision_stride"] != 1:
        raise ValueError("Use the full-rate 20-second comparison")
    seeds = baseline["seeds"] + baseline["holdout"]
    profile = replace(PROFILES["stabilized"], mppi_beta=beta)
    cfg = dict(cfg, samples=profile.samples, iterations=profile.updates)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(
                evaluate, directory, method, seed, cfg, profile, "mppi_variants"
            )
            for method in VARIANTS
            for seed in seeds
        ]
        # For zero-offset Tsallis weights the cutoff controls selectivity.
        narrow = replace(profile, tsallis_cutoff=profile.tsallis_cutoff / beta)
        cutoff_jobs = [
            pool.submit(
                evaluate,
                directory,
                "TsallisMPPI",
                seed,
                cfg,
                narrow,
                "mppi_variants/tsallis_cutoff",
            )
            for seed in seeds
        ]
        rows = [job.result() for job in jobs]
        cutoff_rows = [job.result() for job in cutoff_jobs]
    save(
        studies / "mppi_variants.json",
        dict(
            beta=beta,
            seeds=seeds,
            rows=rows,
            tsallis_cutoff=narrow.tsallis_cutoff,
            cutoff_rows=cutoff_rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--movies-only",
        action="store_true",
        help="Render the first paired start for each completed variant.",
    )
    args = parser.parse_args()
    if args.movies_only:
        movies(args.directory, "mppi_variants", VARIANTS)
        movies(args.directory, "mppi_variants/tsallis_cutoff", ("TsallisMPPI",))
    else:
        run(args.directory, args.workers)
