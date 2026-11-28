"""Generate the portable experiment report from completed episodes."""

import argparse
import base64
import csv
import html
import json
import math
import shutil
from pathlib import Path
from statistics import median
from string import Template

import numpy as np
from plotly.offline import get_plotlyjs_version
from benchmark import TASK_NAMES, METHOD_NAMES
from reports.results import (
    task_study,
    cart_pole_finding,
    goal_criteria,
    load_results,
    protocol,
    recordings,
    training_records,
    walker_holds,
    crane_holds,
    humanoid_holds,
    walker_learning_note,
)

DESCRIPTIONS = {
    "pendulum": "Swing a torque-limited pendulum upright and balance it.",
    "cart_pole": "Accelerate the cart to swing up and stabilize its free pole.",
    "double_cart_pole": "Balance two unactuated links from a moving cart.",
    "push_t": "Use contact from an actuated finger to move a T-shaped block to its target pose.",
    "walker": "Drive a planar walker forward at the target speed of 1.5 m/s.",
    "crane": "Swing a suspended payload to a target in three-dimensional space.",
    "humanoid": "Raise a 23-actuator Unitree G1 from a randomized starting configuration.",
}


def fmt(value, digits=4):
    """Human-readable significant figures across task-specific cost scales."""
    return "—" if value is None else f"{value:.{digits}g}"


def report_heading(tasks):
    if set(tasks) == set(TASK_NAMES):
        return "Predictive control on Kurtz’s seven tasks"
    if len(tasks) == 1:
        return f"{TASK_NAMES[tasks[0]]} predictive control"
    return "Predictive control on selected Kurtz–Burdick tasks"


def main_findings(rows, settings):
    lines = []
    refined_tasks = evaluated_tasks = 0
    for task in settings["tasks"]:
        groups = {
            method: {
                r["seed"]: r["mean_cost"]
                for r in rows
                if r["task"] == task and r["method"] == method
            }
            for method in settings["methods"]
        }
        scores = {method: median(v.values()) for method, v in groups.items()}
        ranked_costs = sorted(set(scores.values()))
        best = ranked_costs[0]
        leaders = ", ".join(
            METHOD_NAMES[m] for m, value in scores.items() if value == best
        )
        runner_up = "—"
        if len(ranked_costs) > 1:
            second = ranked_costs[1]
            methods = ", ".join(METHOD_NAMES[m] for m in scores if scores[m] == second)
            runner_up = f"{methods} (<u>{fmt(second)}</u>)"
        neutral = fmt(scores["neutral"]) if "neutral" in scores else "—"
        pair = "—"
        seeds_better = "—"
        if {"gpc", "gpc_plus"} <= scores.keys():
            matched = groups["gpc"].keys() & groups["gpc_plus"].keys()
            a, b = (median(groups[m][s] for s in matched) for m in ("gpc", "gpc_plus"))
            pair = f"{fmt(a)} → {fmt(b)}"
            count = sum(groups["gpc_plus"][s] < groups["gpc"][s] for s in matched)
            seeds_better = f"{count} of {len(matched)}"
            refined_tasks += b < a
            evaluated_tasks += 1
        lines.append(
            f'<tr><td><button class="task-jump" data-task="{task}">{TASK_NAMES[task]}</button></td>'
            f"<td>{leaders}</td><td>{fmt(best)}</td><td>{runner_up}</td><td>{neutral}</td>"
            f"<td>{pair}</td><td>{seeds_better}</td></tr>"
        )
    refinement = (
        f"GPC+ had a lower median cost than direct GPC on {refined_tasks} of "
        f"{evaluated_tasks} tasks."
        if evaluated_tasks
        else ""
    )
    return "".join(lines), refinement


def load_studies(out):
    studies = {}
    for key, file in [("warm", "warm_start"), ("crane", "crane")]:
        path = out / "studies" / f"{file}.json"
        if path.exists():
            studies[key] = json.loads(path.read_text())
    return studies


def complete_mp4(path):
    """Accept only a complete MP4 containing media and an index."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    boxes = set()
    with path.open("rb") as stream:
        while stream.tell() < size:
            start = stream.tell()
            header = stream.read(8)
            if len(header) != 8:
                return False
            length = int.from_bytes(header[:4], "big")
            header_size = 8
            if length == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    return False
                length = int.from_bytes(extended, "big")
                header_size = 16
            elif length == 0:
                length = size - start
            if length < header_size or start + length > size:
                return False
            if length > header_size:
                boxes.add(header[4:])
            stream.seek(start + length)
    return {b"ftyp", b"moov", b"mdat"} <= boxes


def discover_replays(out, selected):
    by_task = {}
    for (task, method), recording in selected.items():
        if complete_mp4(out / recording.movie):
            by_task.setdefault(task, {})[method] = recording.movie.as_posix()
    return by_task


def warm_study(study):
    settings, summary = study["settings"], study["summary"]
    best = min(summary, key=lambda r: r["mean_cost"])
    rates = [r for r in summary if r["mean_abs_action_rate"] is not None]
    if rates:
        smooth = min(rates, key=lambda r: r["mean_abs_action_rate"])
        rate_finding = f'The smallest mean absolute action rate was {fmt(smooth["mean_abs_action_rate"])} normalized units per second at α = {fmt(smooth["alpha"])}.'
        rate_plot = '<div class="sheet"><h4>Action changes per second</h4><div id="warm-rate"></div></div>'
    else:
        rate_finding = "An action rate requires at least two executed control samples."
        rate_plot = ""
    entries = "".join(
        f'<tr><td>{fmt(r["alpha"])}</td><td>{fmt(r["mean_cost"])}</td>'
        f'<td>{fmt(r["std_cost"])}</td><td>{fmt(r["mean_abs_action_rate"])}</td></tr>'
        for r in summary
    )
    return f"""
    <article class="study" id="warm-start"><div class="study-head">
    <div><h3>Double cart-pole warm starts</h3>
    <p>A warm start blends the previous action sequence with fresh Gaussian noise before flow inference.
    At α = 0 the policy starts from noise. At α = 1 it starts from its previous plan.</p></div>
    <a href="studies/warm_start.json">Warm-start data (JSON)</a></div>
    <p class="finding">The lowest mean cost was {fmt(best["mean_cost"])} at α = {fmt(best["alpha"])}.
    {rate_finding}</p>
    <p class="fine">Each line connects the same held-out initial condition across warm starts.
    The heavy line shows the mean across {len(settings["seeds"])} seeds. Lower values are better
    on each measure. The policy weights and noise draws are paired across settings.</p>
    <div class="grid study-grid"><div class="sheet"><h4>Closed-loop running cost</h4><div id="warm-cost"></div></div>
    {rate_plot}</div>
    <details><summary>Values and representative trajectory</summary>
    <div class="scroll"><table><thead><tr><th>Warm start α</th><th>Mean running cost</th>
    <th>Between-seed SD</th><th>Mean absolute action rate (per s)</th></tr></thead>
    <tbody>{entries}</tbody></table></div><p class="fine">Between-seed SD requires at least two seeds. A dash indicates an unavailable estimate.</p>
    <div class="selector"><label>Seed {study["representative"]["seed"]} trajectory <select id="warm-field">
    <option value="tip_height_m">Pole-tip height (m)</option><option value="action">Normalized action</option>
    <option value="cost">Running cost</option></select></label></div><div id="warm-path" class="chart"></div>
    <p class="fine">The first prespecified held-out seed supplies this trace. The upright double-pole tip is 4 m above the ground.
    The study compares three warm starts for one learned policy and omits the paper’s action-inpainting condition.</p></details>
    </article>"""


def crane_study(study):
    s, summary = study["settings"], study["summary"]
    labels = {
        "nominal": "No randomization",
        "mean": "Mean cost",
        "cvar": "Upper-tail CVaR",
    }
    plant_labels = {"nominal": "Nominal", "mismatched": "Mismatched"}
    total = sum(r["targets"] for r in summary)
    hits = sum(r["hits"] for r in summary)
    completed = sum(r["complete_sequences"] for r in summary)
    table = "".join(
        f'<tr><td>{labels[r["policy"]]}</td><td>{plant_labels[r["plant"]]}</td>'
        f'<td>{r["hits"]} / {r["targets"]}</td><td>{r["censored"]}</td>'
        f'<td>{r["observed_seconds"]:.2f}</td><td>{r["complete_sequences"]}</td></tr>'
        for r in summary
    )
    observed_sequences = (
        "No sequence has an observed time to reach all targets."
        if completed == 0
        else f'{completed} of {len(study["trials"])} sequences reached every target.'
    )
    return f"""
    <article class="study" id="crane-risk"><div class="study-head"><div><h3>Crane under model error</h3>
    <p>We compare training on nominal physics with two forms of domain randomization (DR). The training criterion uses mean cost across {s["domains_per_randomized_policy"]} randomized domains,
    or average cost in the worst {s["cvar_tail_fraction"]:.0%} of those domains (CVaR). Each policy then runs on
    nominal physics and on a crane with damping scaled by {s["mismatched_parameters"]["damping"]:g} and payload mass
    and inertia scaled by {s["mismatched_parameters"]["mass_inertia"]:g}.</p></div>
    <a href="studies/crane.json">Crane data (JSON)</a></div>
    <p class="finding">{hits} of {total} target attempts reached the {s["tolerance"]:g} m tolerance.
    {total-hits} reached the {s["timeout"]:g} s limit. {observed_sequences}</p>
    <p class="fine">Each bar shows the number of hits out of all attempted targets for one policy and plant.
    The remainder timed out. The policies see the same {len(s["target_seeds"])} target sequences, with
    {s["target_count"]} targets per sequence. Their training budgets were smaller than the paper’s.</p>
    <div class="chart study-chart" id="crane-hits"></div>
    <details><summary>Visit counts and time under observation</summary><div class="scroll"><table><thead>
    <tr><th>Training criterion</th><th>Test plant</th><th>Reached / attempted</th>
    <th>Timed out</th><th>Observed time (s)</th><th>Completed sequences</th></tr></thead><tbody>{table}</tbody></table></div>
    <p class="fine">Observed time sums time spent on both reached and timed-out targets. A timed-out target has
    no measured completion time. The records preserve its last distance, closest distance and censoring flag.</p></details></article>"""


def gpc_search_budget(out, episodes):
    """Report the separate search-population sensitivity study on the same fit."""
    path = out / "studies" / "gpc_paper_search.json"
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    rows, costs = [], {}
    for r in episodes:
        if r["method"] == "gpc_plus":
            costs.setdefault(r["task"], []).append(r["mean_cost"])
    if {r["task"] for r in study["summary"]} != set(costs):
        raise ValueError("Search-budget study and main report cover different tasks.")
    for r in study["summary"]:
        t = r["task"]
        if len(costs[t]) != r["seeds"] or median(costs[t]) != r["primary_cost"]:
            raise ValueError(
                f"The primary GPC+ scores in the search-budget study differ for {t}."
            )
        rows.append(
            f'<tr><td>{TASK_NAMES[t]}</td><td>{fmt(r["primary_cost"])}</td><td>{fmt(r["reference_cost"])}</td><td>{r["improved"]} / {r["seeds"]}</td><td>{fmt(r["primary_latency_ms"])} → {fmt(r["reference_latency_ms"])}</td></tr>'
        )
    a, b = study["primary_candidates"], study["reference_candidates"]
    audit_link = (
        ' · <a href="studies/gpc_paper_search_audit.json">Independent replay audit (JSON)</a>'
        if (out / "studies" / "gpc_paper_search_audit.json").is_file()
        else ""
    )
    return f"""
    <article class="study" id="search-budget"><h3>GPC+ with a larger online search</h3>
    <p>The same fitted flow ran on the same initial states with two search budgets. The main comparison requests {a} total candidates over {study["primary_iterations"]} iterations. The separate {b}-candidate search uses {study["reference_gaussian"]} Gaussian and {study["reference_flow"]} flow candidates in {study["reference_iterations"]} iteration, following the paper’s online population setting. Both conditions share their offline training work.</p>
    <p class="fine">A win means lower episode mean running cost with the {b}-candidate search. Costs and decision latencies are medians across evaluation seeds. The main ranking uses the {a}-candidate results.</p>
    <div class="scroll"><table><thead><tr><th>Task</th><th>{a} median cost</th><th>{b} median cost</th><th>Paired wins</th><th>Decision latency (ms), {a} → {b}</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    <p class="fine"><a href="studies/gpc_paper_search.json">Paired search-budget results (JSON)</a>{audit_link}</p></article>
    """


def walker_signals(row):
    """Height, signed pitch, and mean forward torso speed over two complete seconds."""
    window = round(2 / row["tick_dt"])
    observations = row["observations"]
    speed_sum = 0.0
    signals = []
    for i, obs in enumerate(observations):
        speed_sum += obs[10]
        if i >= window:
            speed_sum -= observations[i-window][10]
        signals.append([1.3 + obs[2], math.degrees(math.atan2(obs[1],obs[0])),
                        speed_sum / window if i+1 >= window else None])
    return signals


def build_report(out):
    out = Path(out)
    cfg = json.loads((out / "run.json").read_text())
    settings = cfg["settings"]
    selected = recordings(out, settings)
    rows = load_results(out, settings, selected)
    samples = [
        {
            **{
                k: r[k]
                for k in (
                    "task",
                    "method",
                    "seed",
                    "mean_cost",
                    "terminal_cost",
                    "costs",
                    "tick_dt",
                    "decision_dt",
                    "knots",
                    "horizon",
                    "actuators",
                    "state_size",
                    "physics_dt",
                    "stats",
                )
            },
            "latency": r["latency"],
            "held": r["held"],
            "decisions": len(r["decision_ms"]),
            "path": r["path"],
        }
        for r in rows
    ]
    fields = (
        "task",
        "method",
        "seed",
        "mean_cost",
        "terminal_cost",
        "held",
        "latency",
        "decisions",
        "path",
    )
    with (out / "reported-episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    training = [
        json.loads(p.read_text()) for p in sorted((out / "training").glob("*/*.json"))
    ]
    if (out / "studies/double_cart_pole_planners.json").is_file():
        training = [rec for rec in training if rec["task"] != "double_cart_pole"]
        training.extend(training_records(out, "double_cart_pole"))
    if (out / "studies/walker/training/po_mpc.json").is_file():
        training = [rec for rec in training if rec["task"] != "walker"]
        training.extend(training_records(out, "walker"))
        hybrid = json.loads((out / "training/walker/gpc.json").read_text())
        training.append(dict(hybrid, family="gpc_plus"))
    for task in ("crane", "humanoid"):
        if (out / task_study(task)).is_file():
            training = [rec for rec in training if rec["task"] != task]
            training.extend(training_records(out, task))
    data = {
        "rows": samples,
        "training": training,
        "tasks": {t: TASK_NAMES[t] for t in settings["tasks"]},
        "methods": {m: METHOD_NAMES[m] for m in settings["methods"]},
        "descriptions": DESCRIPTIONS,
        "humanoid_traces": {
            r["method"]: np.column_stack((np.asarray(r["observations"])[:, 0],
                np.rad2deg(np.arccos(np.clip(np.asarray(r["observations"])[:, 3], -1, 1))))).tolist()
            for r in rows if r["task"] == "humanoid" and r["seed"] == settings["seeds"][0]
        },
        "crane_traces": {
            r["method"]: np.column_stack((
                np.linalg.norm(np.asarray(r["observations"])[:, :3], axis=1),
                np.linalg.norm(np.asarray(r["observations"])[:, 3:6], axis=1),
            )).tolist()
            for r in rows if r["task"] == "crane" and r["seed"] == settings["seeds"][0]
        },
        "walker_traces": {r["method"]: walker_signals(r) for r in rows
                          if r["task"] == "walker" and r["seed"] == settings["seeds"][0]},
        "cart_traces": {
            task: {
                r["method"]: r["observations"]
                for r in rows
                if r["task"] == task and r["seed"] == settings["seeds"][0]
            }
            for task in ("cart_pole", "double_cart_pole")
            if task in settings["tasks"]
        },
        "settings": settings,
        "replays": discover_replays(out, selected),
    }
    studies = load_studies(out)
    study_markup = (warm_study(studies["warm"]) if "warm" in studies else "") + (
        crane_study(studies["crane"]) if "crane" in studies else ""
    )
    if "warm" in studies and (out / "studies/double_cart_pole_planners.json").is_file():
        study_markup = study_markup.replace(
            "A warm start blends", "This separate experiment uses a flow trained in physical control coordinates. A warm start blends"
        )
    data["studies"] = studies
    readout, refinement = main_findings(samples, settings)
    thumbs = []
    for t in settings["tasks"]:
        image = out / "models" / f"{t}.jpg"
        picture = ""
        if image.exists():
            encoded = base64.b64encode(image.read_bytes()).decode("ascii")
            picture = f'<img alt="{TASK_NAMES[t]} MuJoCo model" src="data:image/jpeg;base64,{encoded}">'
        thumbs.append(
            f'<button class="task-pick" data-task="{t}">{picture}<span>{TASK_NAMES[t]}</span></button>'
        )
    quality = (
        gpc_search_budget(out, rows)
        if not (out / "studies/cart_pole_learned.json").exists()
        else ""
    )
    source = Path(__file__).with_name("report_layout.in").read_text()
    source = Template(source).substitute(
        jsver=get_plotlyjs_version(),
        heading=html.escape(report_heading(settings["tasks"])),
        embedded=json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"),
        readout=readout,
        refinement=refinement,
        studies=study_markup,
        study_nav='<a href="#studies">Studies</a>' if study_markup else "",
        study_hidden="" if study_markup else " hidden",
        study_intro={
            (
                "warm",
                "crane",
            ): "The double cart-pole tests how the flow uses its previous plan. The crane tests how training under model uncertainty affects target acquisition.",
            (
                "warm",
            ): "The double cart-pole tests how the flow uses its previous plan.",
            (
                "crane",
            ): "The crane tests how training under model uncertainty affects target acquisition.",
        }.get(tuple(studies), ""),
        thumbs="".join(thumbs),
        tasks=len(settings["tasks"]),
        episodes=len(rows),
        methods=len(set(settings["methods"]) - {"neutral"}),
        seeds=len(settings["seeds"]),
        seconds=f'{settings["seconds"]:g}',
        samples=settings["samples"],
        replay_seed=settings["seeds"][0],
        seedlist=", ".join(map(str, settings["seeds"])),
        walker_learning=walker_learning_note(out),
        provenance=html.escape(json.dumps(cfg, indent=2)),
        protocol=protocol(out, settings),
        criteria=goal_criteria(settings) + walker_holds(out) + crane_holds(out) + humanoid_holds(out),
        cart_finding=cart_pole_finding(out, rows),
        quality=(
            ('<section id="quality" class="section">' + quality + "</section>")
            if quality
            else ""
        ),
        quality_nav='<a href="#quality">Learned controllers</a>' if quality else "",
    )
    # Keep the methods link usable when the report directory is moved or shared.
    source_dir = Path(__file__).resolve().parent
    methods_dir = out / "methods"
    methods_dir.mkdir(exist_ok=True)
    documents = (
        "README.md",
        "TASKS.md",
        "PLANNERS.md",
        "LEARNING.md",
        "PAPER_SETTINGS.md",
        "THIRD_PARTY.md",
    )
    for name in documents:
        shutil.copyfile(source_dir / name, methods_dir / name)
    shutil.copytree(
        source_dir / "LICENSES", methods_dir / "LICENSES", dirs_exist_ok=True
    )
    (out / "index.html").write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "results",
    )
    build_report(parser.parse_args().directory)
