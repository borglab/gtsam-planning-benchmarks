"""Evaluate a frozen GPC flow at the online sample count in Kurtz & Burdick."""

import json
from dataclasses import replace
from statistics import median

REFERENCE_SAMPLES = 128


def path_for(out, task, seed):
    return out / "studies" / "gpc_paper_search" / task / f"gpc_plus-{seed}.json"


def evaluate(out, task, learner, seeds, settings):
    from benchmark import episode, save

    reference = replace(learner, samples=REFERENCE_SAMPLES, iterations=1)
    config = dict(settings, samples=REFERENCE_SAMPLES, iterations=1)
    for seed in seeds:
        target = path_for(out, task, seed)
        if not target.exists():
            save(target, episode(task, "gpc_plus", seed, config, reference))


def summarize(out, settings):
    from benchmark import save

    pairs, summary = [], []
    for task in settings["tasks"]:
        group = []
        for seed in settings["seeds"]:
            filename = f"gpc_plus-{seed}.json"
            primary = json.loads((out / "episodes" / task / filename).read_text())
            path = path_for(out, task, seed)
            reference = json.loads(path.read_text())
            if any(
                primary[key] != reference[key]
                for key in (
                    "initial_hash",
                    "seed",
                    "task",
                    "method",
                    "tick_dt",
                    "decision_dt",
                    "horizon",
                    "knots",
                )
            ):
                raise ValueError(
                    f"Unpaired paper-budget episode for {task}, seed {seed}"
                )
            if reference["stats"]["rollouts"] != REFERENCE_SAMPLES * len(
                reference["decision_ms"]
            ):
                raise ValueError(
                    "GPC+ paper-budget evaluation did not score 128 plans per decision"
                )
            group.append(
                dict(
                    task=task,
                    seed=seed,
                    initial_hash=primary["initial_hash"],
                    primary_cost=primary["mean_cost"],
                    reference_cost=reference["mean_cost"],
                    primary_latency_ms=median(primary["decision_ms"]),
                    reference_latency_ms=median(reference["decision_ms"]),
                    reference_episode=path.relative_to(out).as_posix(),
                )
            )
        pairs.extend(group)
        summary.append(
            dict(
                task=task,
                seeds=len(group),
                improved=sum(
                    row["reference_cost"] < row["primary_cost"] for row in group
                ),
                **{
                    key: median(row[key] for row in group)
                    for key in (
                        "primary_cost",
                        "reference_cost",
                        "primary_latency_ms",
                        "reference_latency_ms",
                    )
                },
            )
        )
    save(
        out / "studies" / "gpc_paper_search.json",
        dict(
            primary_candidates=settings["samples"],
            primary_iterations=settings["iterations"],
            reference_candidates=REFERENCE_SAMPLES,
            reference_iterations=1,
            reference_flow=64,
            reference_gaussian=64,
            summary=summary,
            episodes=pairs,
        ),
    )
