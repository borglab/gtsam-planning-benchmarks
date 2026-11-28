"""Compare physical goal attainment on paired training budgets and episode lengths.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import LEARNED, METHOD_NAMES, TASK_NAMES, save


HOLD_SECONDS = 2.0
CRITERIA = {
    "pendulum": "Pole within 15° of upright, angular speed ≤ 1 rad/s.",
    "cart_pole": "Pole within 15° of upright, cart within 0.25 m of center and moving at ≤ 0.5 m/s, pole speed ≤ 1 rad/s.",
    "double_cart_pole": "Both links within 15° of world upright, each absolute link speed ≤ 1 rad/s, cart within 0.25 m of center and moving at ≤ 0.5 m/s.",
    "push_t": "Block within 0.03 m and 10° of its target pose.",
    "walker": "Torso ≥ 0.9 m high and within 30° of upright throughout, with mean forward torso speed within 0.3 m/s of the 1.5 m/s target.",
    "crane": "Payload within 0.15 m of target with speed ≤ 0.25 m/s.",
    "humanoid": "Torso IMU ≥ 0.8 m high and within 25° of upright.",
}


def held(task, obs):
    """Check one two-second window of post-action observations in physical units."""
    c15 = np.cos(np.deg2rad(15))
    if task == "pendulum":
        return np.all((-obs[:, 0] >= c15) & (np.abs(obs[:, 2]) <= 1))
    if task in ("cart_pole", "double_cart_pole"):
        v = obs[:, 3:] if task == "cart_pole" else obs[:, 5:]
        ok = (
            (np.abs(obs[:, 0]) <= 0.25)
            & (np.abs(v[:, 0]) <= 0.5)
            & (-obs[:, 1] >= c15)
            & (np.abs(v[:, 1]) <= 1)
        )
        if task == "double_cart_pole":
            # The second hinge angle and speed are relative to the first link.
            cos_world = obs[:, 1] * obs[:, 3] - obs[:, 2] * obs[:, 4]
            ok &= (-cos_world >= c15) & (np.abs(v[:, 1] + v[:, 2]) <= 1)
        return np.all(ok)
    if task == "push_t":
        # The benchmark fixes the goal's planar position at the origin.
        return np.all(
            (np.linalg.norm(obs[:, 2:4], axis=1) <= 0.03)
            & (np.abs(obs[:, 4]) <= np.deg2rad(10))
        )
    if task == "walker":
        # In the pinned XML the torso's root slide starts 1.3 m above the plane.
        upright = (1.3 + obs[:, 2] >= 0.9) & (obs[:, 0] >= np.cos(np.deg2rad(30)))
        return np.all(upright) and abs(obs[:, 10].mean() - 1.5) <= 0.3
    if task == "crane":
        return np.all(
            (np.linalg.norm(obs[:, :3], axis=1) <= 0.15)
            & (np.linalg.norm(obs[:, 3:6], axis=1) <= 0.25)
        )
    if task == "humanoid":
        return np.all((obs[:, 0] >= 0.8) & (obs[:, 3] >= np.cos(np.deg2rad(25))))
    raise ValueError(f"Unknown task: {task}")


def endpoint(episode, seconds):
    dt = episode["tick_dt"]
    end, count = round(seconds / dt), round(HOLD_SECONDS / dt)
    if count < 1 or end < count or end > len(episode["costs"]):
        raise ValueError("The episode must cover the entire hold window")
    window = slice(end - count, end)
    observations = np.asarray(episode["observations"][window], dtype=float)
    if len(observations) != count or not np.isfinite(observations).all():
        raise ValueError("Invalid observation window")
    return bool(held(episode["task"], observations))


def compare(baseline, extended):
    runs = [json.loads((d / "run.json").read_text()) for d in (baseline, extended)]
    a, b = (r["settings"] for r in runs)
    variable = {"seconds", "cycles", "po_cycles"}
    if {k: v for k, v in a.items() if k not in variable} != {
        k: v for k, v in b.items() if k not in variable
    } or any(b[k] <= a[k] for k in variable):
        raise ValueError(
            "Expected paired settings with more training cycles and evaluation time"
        )
    for key in (
        "mujoco",
        "numpy",
        "source",
        "model_tree",
        "upstream",
        "bindings",
        "native_libraries",
    ):
        if runs[0]["provenance"].get(key) != runs[1]["provenance"].get(key):
            raise ValueError(f"Run provenance differs: {key}")

    rows = []
    for task in b["tasks"]:
        for method in b["methods"]:
            for seed in b["seeds"]:
                path = Path("episodes") / task / f"{method}-{seed}.json"
                old, new = (
                    json.loads((d / path).read_text()) for d in (baseline, extended)
                )
                if (
                    old["initial_hash"] != new["initial_hash"]
                    or old["tick_dt"] != new["tick_dt"]
                ):
                    raise ValueError(f"Unpaired episodes: {path}")
                # Controllers without learned weights must replicate their old trajectory.
                if method not in LEARNED:
                    length = len(old["costs"])
                    for field in ("controls", "costs", "observations"):
                        if old[field] != new[field][:length]:
                            raise ValueError(
                                f"{path}: {field} changed in the shared prefix"
                            )
                rows.append(
                    dict(
                        task=task,
                        method=method,
                        seed=seed,
                        held=[
                            endpoint(old, a["seconds"]),
                            endpoint(new, a["seconds"]),
                            endpoint(new, b["seconds"]),
                        ],
                    )
                )
    return dict(
        seconds=[a["seconds"], b["seconds"]],
        gpc_cycles=[a["cycles"], b["cycles"]],
        po_cycles=[a["po_cycles"], b["po_cycles"]],
        seeds=b["seeds"],
        tasks=b["tasks"],
        methods=b["methods"],
        rows=rows,
    )


def section(directory):
    path = directory / "studies" / "settling.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text())
    short, long = data["seconds"]
    outcomes = [r["held"] for r in data["rows"]]
    original, trained, final = (sum(stage) for stage in zip(*outcomes))
    gained = sum(not early and late for _, early, late in outcomes)
    lost = sum(early and not late for _, early, late in outcomes)
    rows = []
    for method in data["methods"]:
        cells = []
        for task in data["tasks"]:
            matched = [
                r["held"]
                for r in data["rows"]
                if r["task"] == task and r["method"] == method
            ]
            counts = [sum(stage) for stage in zip(*matched)]
            cells.append(f"<td>{counts[0]} / {counts[1]} / <b>{counts[2]}</b></td>")
        rows.append(
            f'<tr><th scope="row">{METHOD_NAMES[method]}</th>{"".join(cells)}</tr>'
        )
    headers = "".join(f'<th scope="col">{TASK_NAMES[t]}</th>' for t in data["tasks"])
    criteria = "".join(
        f"<li><b>{TASK_NAMES[t]}.</b> {CRITERIA[t]}</li>" for t in data["tasks"]
    )
    return f"""<section id="settling"><h2>Did the controller hold the goal?</h2>
<p>At {short:g} seconds, {original} of {len(outcomes)} episodes met the hold criterion with original
training and {trained} did with longer training. At {long:g} seconds, {final} met it.
Between those checkpoints, {gained} gained a hold and {lost} lost one.</p>
<p>Each cell counts successes among {len(data['seeds'])} paired starts in three conditions:
original training at {short:g} s / longer training at {short:g} s / <b>longer training at {long:g} s</b>.
The first two counts compare training at equal elapsed time. The last two compare the same fitted
controller at two times in the same episode. Controllers without offline training share their initial trajectories.</p>
<div class="scroll"><table><thead><tr><th scope="col">Controller</th>{headers}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<details><summary>Physical goal criteria and training budgets</summary><p>These benchmark tolerances
measure the final {HOLD_SECONDS:g} seconds before each checkpoint. Each condition must hold at every recorded
control tick, except for the walker’s speed, which is averaged over the window. Passing an earlier window
does not guarantee the controller stays at the goal. These tolerances were selected for this comparison.</p>
<ul>{criteria}</ul><p>GPC collection cycles: {data['gpc_cycles'][0]} and {data['gpc_cycles'][1]}.
PO-MPC collection cycles: {data['po_cycles'][0]} and {data['po_cycles'][1]}. Training and evaluation
seeds are disjoint. The online planning budget and feedback rate are identical.</p></details></section>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("extended", type=Path)
    args = parser.parse_args()
    save(
        args.extended / "studies" / "settling.json",
        compare(args.baseline, args.extended),
    )
