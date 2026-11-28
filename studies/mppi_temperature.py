"""Measure vanilla MPPI's cart-pole sensitivity to inverse temperature.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import gtsam
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import episode, save
from planners import Planner
from studies.cart_pole import HOLDOUT, PROFILES, metrics

sys.path.insert(0, str(ROOT / "tests"))
from audit_results import replay

BETAS = (1, 8, 32, 128, 512, 2048, 8192)
FRESH = tuple(range(301, 311))
CONFIRMATION = tuple(range(401, 411))


class WeightDiagnostics(Planner):
    """Observe the existing MPPI batch without drawing or scoring extra candidates."""

    def _score_batch(self, state, controls):
        costs = super()._score_batch(state, controls)
        weights = gtsam.MPPI(self.mppi_beta).weights(costs)
        self.stats.setdefault("effective_samples", []).append(1.0 / (weights @ weights))
        self.stats.setdefault("largest_weight", []).append(weights.max())
        if not self.stats["decisions"]:
            self.stats["initial_cost_scale"] = self.scale
            self.stats["initial_costs"] = costs
            self.stats["initial_weights"] = weights
            best = int(np.argmin(costs))
            self.stats["initial_best_action"] = float(
                np.clip(controls[0, best * self.h], -1, 1)
            )
        return costs


@dataclass(frozen=True)
class Temperature:
    beta: float

    def make_planner(self, method, seed, task):
        profile = PROFILES["stabilized"]
        return WeightDiagnostics(
            method,
            task,
            task.knots,
            profile.samples,
            seed,
            profile.updates,
            sigma=profile.sigma,
            advance=profile.advance,
            scale_noise=profile.scale_noise,
            exact_budget=True,
            mppi_beta=self.beta,
        )


def evaluate(job):
    directory, cfg, beta, seed = job
    row = episode("cart_pole", "MPPI", seed, cfg, Temperature(beta))
    stats = row["stats"]
    if (
        stats["rollouts"] != 128 * stats["decisions"] + 8
        or stats["calibration_rollouts"] != 8
    ):
        raise ValueError("Incorrect cart-pole search or calibration budget")
    study = directory / "studies"
    path = study / "mppi_temperature" / str(beta) / "cart_pole" / f"MPPI-{seed}.json"
    save(path, row)
    audit = replay((path, cfg))
    reference = study / "cart_pole_planners" / "cart_pole" / path.name
    if seed not in (*FRESH, *CONFIRMATION):
        old = json.loads(reference.read_text())
        if old["initial_hash"] != row["initial_hash"] or (
            beta == 1 and old["controls"] != row["controls"]
        ):
            raise ValueError("Paired start or baseline control mismatch")
    window = round(2 / row["tick_dt"])
    ess, peak = stats["effective_samples"], stats["largest_weight"]
    return dict(
        beta=beta,
        **metrics(row),
        initial_action=row["controls"][0][0],
        initial_best_action=stats["initial_best_action"],
        initial_best_weight=peak[0],
        swing_ess=np.median(ess[:window]),
        balance_ess=np.median(ess[-window:]),
        balance_best_weight=np.median(peak[-window:]),
        replay_ticks=audit[3],
        max_cost_error=audit[5],
        max_observation_error=audit[6],
    )


def run(directory, workers):
    cfg = json.loads((directory / "run.json").read_text())["settings"]
    if cfg["seconds"] != 20 or cfg["decision_stride"] != 1:
        raise ValueError("Use the full-rate 20-second cart-pole comparison")
    cfg = dict(cfg, samples=128, iterations=1)
    original, paired = cfg["seeds"], HOLDOUT["stabilized"]
    seeds = (*original, *paired, *FRESH, *CONFIRMATION)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Temperature selection and validation require disjoint seeds")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(
                evaluate, [(directory, cfg, b, s) for b in BETAS for s in original]
            )
        )
        eligible = [
            b
            for b in BETAS
            if all(r["held10"] and r["held"] for r in rows if r["beta"] == b)
        ]
        if not eligible:
            raise ValueError("No tested inverse temperature held all tuning starts")
        chosen = min(eligible)
        print(
            f"Selected inverse temperature {chosen} on the original starts", flush=True
        )
        rows.extend(
            pool.map(evaluate, [(directory, cfg, chosen, s) for s in (*paired, *FRESH)])
        )
        # The colder follow-up repeats the paired trials and adds a separate
        # confirmation group that was never used to inspect or choose beta.
        colder = BETAS[-1]
        confirm_seeds = (
            CONFIRMATION if chosen == colder else (*paired, *FRESH, *CONFIRMATION)
        )
        rows.extend(
            pool.map(evaluate, [(directory, cfg, colder, s) for s in confirm_seeds])
        )
    save(
        directory / "studies" / "mppi_temperature.json",
        dict(
            selected=chosen,
            colder=colder,
            confirmation=CONFIRMATION,
            betas=BETAS,
            original=original,
            paired=paired,
            fresh=FRESH,
            rows=rows,
        ),
    )


def render_movie(directory):
    import shutil

    import mujoco
    from media.render_replays import HEIGHT, WIDTH, render_clip
    from tasks import Task

    path = directory / "studies" / "mppi_temperature.json"
    study = json.loads(path.read_text())
    seed = study["original"][0]
    target = path.with_suffix("")
    row = json.loads(
        (target / str(study["colder"]) / "cart_pole" / f"MPPI-{seed}.json").read_text()
    )
    task = Task("cart_pole", seed)
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))
    with mujoco.Renderer(task.model, height=HEIGHT, width=WIDTH) as renderer:
        render_clip(task, row, target / "tuned.mp4", renderer, ffmpeg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--movie",
        action="store_true",
        help="Render the colder fixed-temperature controller on the first tuning seed.",
    )
    args = parser.parse_args()
    run(args.directory, args.workers)
    if args.movie:
        render_movie(args.directory)
