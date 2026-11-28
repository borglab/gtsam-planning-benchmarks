"""Render an offline HTML comparison from an audited Kurtz run.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
from collections import defaultdict
from html import escape
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import METHOD_NAMES, TASK_NAMES
from studies.settling import HOLD_SECONDS
from reports.results import (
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


def number(value):
    return f"{value:,.4g}"


def table(headers, rows, caption):
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    body = "".join("<tr>" + "".join(row) + "</tr>" for row in rows)
    return (
        f'<div class="scroll"><table><caption>{escape(caption)}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def summarize(directory, output):
    run = json.loads((directory / "run.json").read_text())
    settings = run["settings"]
    tasks, methods, seeds = (settings[k] for k in ("tasks", "methods", "seeds"))
    audit = json.loads((directory / "audit.json").read_text())
    if audit["missing"] or audit["replayed"] != len(tasks) * len(methods) * len(seeds):
        raise ValueError("A complete seven-task replay audit is required")
    episodes = load_results(directory, settings, recordings(directory, settings))
    current_audit = directory / "reported-audit.json"
    if current_audit.is_file():
        measured = json.loads(current_audit.read_text())
        if (
            measured["missing"]
            or measured["replayed"] != len(episodes)
            or measured["execution_ticks"] != sum(len(r["costs"]) for r in episodes)
        ):
            raise ValueError("Replay audit does not cover the reported episodes")
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode["task"], episode["method"]].append(episode)

    def performance(metric, highlight=False):
        seconds = settings["seconds"]
        values = {
            (t, m): median(r[metric] for r in groups[t, m])
            for t in tasks
            for m in methods
        }
        leaders = {t: sorted({values[t, m] for m in methods})[:2] for t in tasks}
        rows = []
        for m in methods:
            row = [f'<th scope="row">{escape(METHOD_NAMES[m])}</th>']
            for t in tasks:
                cost = values[t, m]
                if not highlight:
                    row.append(f"<td>{number(cost)}</td>")
                    continue
                label = f"{cost:.2g}"
                style = ""
                if cost == leaders[t][0]:
                    label = f"<strong>{label}</strong>"
                    style = ' class="best"'
                elif cost in leaders[t][1:]:
                    label = f"<u>{label}</u>"
                if seconds >= HOLD_SECONDS:
                    group = groups[t, m]
                    successes = sum(r["held"] for r in group)
                    label += f' <span class="rate" title="{successes}/{len(group)} starts">({successes / len(group):.0%})</span>'
                row.append(f'<td{style} title="Median cost {cost:.6g}">{label}</td>')
            rows.append(row)
        caption = "Median of per-episode median decision times, in milliseconds"
        if highlight:
            caption = (
                f"Median episode mean running cost (success rate). Success is the share of "
                f"evaluated starts meeting the task’s goal criterion over the final {HOLD_SECONDS:g} seconds."
                if seconds >= HOLD_SECONDS
                else f"Median episode mean running cost. The {seconds:g}-second episodes are too short for the {HOLD_SECONDS:g}-second hold test."
            )
        return table(["Controller", *(TASK_NAMES[t] for t in tasks)], rows, caption)

    def row(label, cells):
        return [
            f'<th scope="row">{escape(label)}</th>',
            *(f"<td>{escape(str(value))}</td>" for value in cells),
        ]

    walker_learning = walker_learning_note(directory)
    learned = []
    for task in tasks:
        direct, refined = [
            {r["seed"]: r["mean_cost"] for r in groups[task, method]}
            for method in ("gpc", "gpc_plus")
        ]
        paired = sorted(direct.keys() & refined.keys())
        differences = [refined[s] - direct[s] for s in paired]
        gpc, po = training_records(directory, task)
        learned.append(
            row(
                TASK_NAMES[task],
                [
                    f"{sum(d < 0 for d in differences)} / {len(paired)}",
                    number(median(differences)),
                    f'{gpc["physics_steps"]:,}',
                    f'{po["physics_steps"]:,}',
                ],
            )
        )
    learning = table(
        [
            "Task",
            "GPC+ wins",
            "Median cost change",
            "GPC training steps",
            "PO-MPC training steps",
        ],
        learned,
        "Paired GPC costs and offline simulator work",
    )
    double_notes = ""
    if (directory / "studies/double_cart_pole_planners.json").is_file():
        double_notes = (
            " Double cart-pole counts include the demonstration rollouts and explicit tracking steps. "
            "The 22,400 finite-difference linearizations are counted separately in the full report."
        )
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Learning to plan · Seven MuJoCo tasks</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;color:#182c2b;background:#faf9f5;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:80rem;margin:auto;padding:clamp(1rem,4vw,4rem)}}h1,h2{{font-family:Georgia,serif;font-weight:500;line-height:1.12}}
h1{{font-size:clamp(2.6rem,6vw,5rem);letter-spacing:-.045em;margin:.2em 0}}h2{{margin:1.5em 0 .35em;font-size:2rem}}
p{{max-width:78ch}}header{{border-top:5px solid #17665b;padding-top:1.3rem}}
.scope{{color:#29625b;font-weight:600}}.scroll{{overflow:auto;margin:1.4rem 0}}
table{{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums;background:#fff}}
caption{{text-align:left;color:#425652;padding:.45rem 0;font-size:.85rem}}
th,td{{padding:.46rem .7rem;border-bottom:1px solid #d9dfd8;text-align:right}}thead th{{background:#e8eee8;vertical-align:bottom}}
th:first-child{{text-align:left;min-width:9rem}}tbody th{{font-weight:520}}
u{{text-underline-offset:.16em}}td.best{{background:#d5eadd;color:#145140}}details{{border-top:1px solid #b6c4bc;padding:1rem 0}}
td[title]{{white-space:nowrap}}.rate{{font-size:.85em;color:#425652}}
summary{{cursor:pointer;font-weight:650}}footer{{margin-top:2rem;border-top:1px solid #879b92;color:#435650;font-size:.88rem}}
@media print{{body{{background:white}}main{{padding:0}}table{{font-size:9pt}}}}
</style><main><header><span class="scope">GTSAM · Experimental planning</span>
<h1>Learning to plan</h1><p>{len(methods)} control methods on {len(tasks)} MuJoCo tasks from Kurtz and Burdick.
{protocol(directory, settings)}
Lower cost is better within a task. The task objectives use different units and scales.</p></header>
<h2>Closed-loop cost</h2><p>The lowest median cost in each task is highlighted. The second-lowest distinct cost is underlined. Rankings use unrounded costs. A difference between
medians alone does not establish a statistically reliable ranking.{walker_learning}</p>{cart_pole_finding(directory, episodes)}{performance("mean_cost", True)}{walker_holds(directory)}{crane_holds(directory)}{humanoid_holds(directory)}
<h2>Paired GPC and GPC+ costs</h2><p>GPC executes a flow-generated plan. GPC+ uses a
frozen flow to propose candidates for predictive sampling. A win means a lower cost on the same
seed. Negative cost changes favor GPC+. Training steps count offline simulator work for one fit per task, including any demonstrations used by that fit.{double_notes}</p>{learning}
{goal_criteria(settings)}<details><summary>Decision times</summary><p>Timing includes the Python interface and
worker contention. Smooth MPPI evaluates individual knots through callbacks, while the Gaussian batch methods use vectorized MuJoCo rollouts. For configurations without a task-specific budget, search controllers target {settings["samples"]} candidates per decision over
{settings["iterations"]} iterations. Direct GPC executes one flow, and PO-MPC searches in its learned model.</p>
{performance("latency")}</details><footer><p>The comparison covers {len(episodes)} episodes and
{sum(len(r["costs"]) for r in episodes):,} control ticks. Common evaluation seeds {", ".join(map(str, seeds))}.
Training seed {settings["training_seed"]}. The default training configuration uses {settings["cycles"]} GPC collection cycles and {settings["po_cycles"]} PO-MPC cycles of {settings["train_steps"]} steps. MuJoCo {escape(run["provenance"]["mujoco"])} and NumPy {escape(run["provenance"]["numpy"])}. The CPU models and training budgets differ from the authors’ reported experiments.
The benchmark README provides the commands for the detailed interactive report and per-episode records.</p></footer></main></html>"""
    output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.directory, args.output)
