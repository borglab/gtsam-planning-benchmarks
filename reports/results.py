"""Select the measured controller configurations shared by both Kurtz reports.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median

from benchmark import METHOD_NAMES, TASK_NAMES
from studies.settling import CRITERIA, HOLD_SECONDS, endpoint


@dataclass(frozen=True)
class Recordings:
    directory: Path
    seeds: tuple
    movie: Path


def task_study(task):
    """Path to the paired controller study, separate from crane domain randomization."""
    name = "crane_settling" if task == "crane" else task
    return Path("studies") / f"{name}.json"


def recordings(out, settings):
    """Choose one evaluated configuration per task and controller, independent of score."""
    seeds = tuple(settings["seeds"])
    selected = {
        (t, m): Recordings(
            Path("episodes") / t, seeds, Path("replays") / t / f"{m}-{seeds[0]}.mp4"
        )
        for t in settings["tasks"]
        for m in settings["methods"]
    }
    studies = Path("studies")
    if (out / studies / "pendulum_feedback.json").is_file():
        folder = studies / "pendulum_feedback" / "pendulum"
        for method in ("TubeMPPI", "RobustMPPI"):
            selected["pendulum", method] = Recordings(
                folder, seeds, folder / f"{method}-{seeds[0]}.mp4"
            )

    def manifest(name):
        return json.loads((out / studies / f"{name}.json").read_text())

    if (out / studies / "double_cart_pole.json").is_file():
        study = manifest("double_cart_pole")
        folder = studies / "double_cart_pole"
        selected["double_cart_pole", "PredictiveSampling"] = Recordings(
            folder / "double_cart_pole",
            tuple(study["seeds"] + study["holdout"]),
            folder / f"PredictiveSampling-{seeds[0]}.mp4",
        )

    if (out / studies / "double_cart_pole_planners.json").is_file():
        study = manifest("double_cart_pole_planners")
        folder = studies / "double_cart_pole_planners"
        for method in study["methods"]:
            selected["double_cart_pole", method] = Recordings(
                folder / "double_cart_pole",
                tuple(study["seeds"] + study["holdout"]),
                folder / f"{method}-{seeds[0]}.mp4",
            )

    for task in ("walker", "crane", "humanoid"):
        if (out / task_study(task)).is_file():
            study = json.loads((out / task_study(task)).read_text())
            for method in study["methods"]:
                folder = studies / task / study.get("profiles", {}).get(method, "")
                selected[task, method] = Recordings(
                    folder / task,
                    tuple(study["seeds"] + study["holdout"]),
                    folder / f"{method}-{seeds[0]}.mp4",
                )

    def cart(method, folder, paired, movie):
        selected["cart_pole", method] = Recordings(
            studies / folder / "cart_pole", tuple(paired), studies / folder / movie
        )

    if (out / studies / "cart_pole.json").is_file():
        study = manifest("cart_pole")
        folder = studies / "cart_pole"
        selected["cart_pole", "PredictiveSampling"] = Recordings(
            folder / "stabilized/cart_pole",
            tuple(study["seeds"] + study["holdout"]["stabilized"]),
            folder / "stabilized.mp4",
        )

    for name in ("cart_pole_planners", "cart_pole_learned"):
        if (out / studies / f"{name}.json").is_file():
            study = manifest(name)
            for method in {r["method"] for r in study["rows"]}:
                cart(
                    method,
                    "cart_pole_planners",
                    study["seeds"] + study["holdout"],
                    f"{method}.mp4",
                )

    if (out / studies / "mppi_temperature.json").is_file():
        study = manifest("mppi_temperature")
        folder = studies / "mppi_temperature"
        # Keep the cross-controller comparison paired. Confirmation seeds are reported separately.
        paired = tuple(study["original"] + study["paired"])
        selected["cart_pole", "MPPI"] = Recordings(
            folder / str(study["colder"]) / "cart_pole", paired, folder / "tuned.mp4"
        )

    if (out / studies / "mppi_variants.json").is_file():
        study = manifest("mppi_variants")
        for method in {r["method"] for r in study["rows"]}:
            folder = (
                "mppi_variants/tsallis_cutoff"
                if method == "TsallisMPPI"
                else "mppi_variants"
            )
            cart(method, folder, study["seeds"], f"{method}.mp4")
    if not selected or any(
        not r.seeds or len(set(r.seeds)) != len(r.seeds) for r in selected.values()
    ):
        raise ValueError(
            "Expected a nonempty comparison with unique starts for each controller"
        )
    return selected


def load_results(out, settings, selected):
    """Read scores, hold outcomes, timings and traces from the same episode."""
    rows = []
    resets = {}
    for (task, method), source in selected.items():
        for seed in source.seeds:
            path = source.directory / f"{method}-{seed}.json"
            r = json.loads((out / path).read_text())
            if (r["task"], r["method"], r["seed"]) != (task, method, seed):
                raise ValueError(f"Episode identity mismatch in {path}")
            if resets.setdefault((task, seed), r["initial_hash"]) != r["initial_hash"]:
                raise ValueError(f"Unpaired initial state in {path}")
            seconds = settings["seconds"]
            if len(r["costs"]) != round(seconds / r["tick_dt"]):
                raise ValueError(f"Wrong episode duration in {path}")
            rows.append(
                dict(
                    **r,
                    path=path.as_posix(),
                    latency=median(r["decision_ms"]),
                    held=endpoint(r, seconds) if seconds >= HOLD_SECONDS else None,
                )
            )
    return rows


def training_records(directory, task):
    """Return offline work for the policies whose episodes appear in the tables."""
    if task in ("walker", "crane", "humanoid") and (directory / task_study(task)).is_file():
        profiles = json.loads((directory / task_study(task)).read_text()).get("profiles", {})
        base = directory / "studies" / task
        return [
            json.loads((base / profiles.get(family, "") / "training" / f"{family}.json").read_text())
            for family in ("gpc", "po_mpc")
        ]
    folder = directory / "studies/double_cart_pole_planners"
    if task != "double_cart_pole" or not folder.with_suffix(".json").exists():
        return [
            json.loads((directory / "training" / task / f"{family}.json").read_text())
            for family in ("gpc", "po_mpc")
        ]
    flow, po = [
        json.loads((folder / f"training-{name}.json").read_text())
        for name in ("flow", "po_mpc")
    ]
    reference_seed_count = len(flow["prior_seeds"])
    decisions = flow["teacher_decisions_per_episode"]
    teacher = flow["teacher_rollouts_per_episode"] * 80 + 2 * decisions
    for rec, count in ((flow, flow["teacher_episodes"]), (po, reference_seed_count)):
        rec["demonstration_physics_steps"] = count * teacher
        rec["tracking_linearizations"] = reference_seed_count * decisions * 2
        rec["physics_steps"] = (
            rec.get("physics_steps", 0)
            + rec["demonstration_physics_steps"]
            + rec["tracking_linearizations"]
        )
    return flow, po


def protocol(out, settings):
    text = f'All controllers share {len(settings["seeds"])} initial conditions per task. Each episode lasts {settings["seconds"]:g} seconds.'
    if (out / "studies/mppi_variants.json").exists():
        study = json.loads((out / "studies/mppi_variants.json").read_text())
        text += (
            f' The single cart-pole uses {len(study["seeds"])} paired starts for the 14 search controllers, '
            f'with 128 trajectories per decision. Direct GPC and neutral input use the {len(settings["seeds"])} common starts. '
            f"The warm start advances by 20 ms and exploration narrows near balance. "
            f'MPPI uses inverse temperature β = {study["beta"]:,} on calibrated costs. '
            f'Tsallis uses shape 2 and cutoff {study["tsallis_cutoff"]:.6g}.'
        )
    if (out / "studies/double_cart_pole.json").is_file():
        study = json.loads((out / "studies/double_cart_pole.json").read_text())
        rows = study["rows"]
        text += (
            f' Double cart-pole predictive sampling held {sum(r["held"] for r in rows)}/{len(rows)} starts '
            "with 128 trajectories per decision. It centers 32 candidates on a local balance plan "
            "and adds a bounded quadratic terminal value when scoring candidates. "
            "All reported episode costs use the released task objective."
        )
    if (out / "studies/double_cart_pole_planners.json").is_file():
        study = json.loads((out / "studies/double_cart_pole_planners.json").read_text())
        holds = study["holds"]
        prior = holds["prior"]
        total = len(study["seeds"]) + len(study["holdout"])
        direct, hybrid, model = (
            sum(holds[m].values()) for m in ("gpc", "gpc_plus", "po_mpc")
        )
        text += (
            " All 15 double cart-pole controllers use the same five tuning and ten held-out starts. "
            "Search uses 128 trajectories per decision. Direct GPC uses one flow draw. "
            "The three learned controllers use residual actions around a feedback prior fitted "
            "on independent swing-up demonstrations. With zero residual the prior alone held "
            f'{prior["tuning"]}/5 tuning and {prior["heldout"]}/10 held-out starts. '
            f"Direct GPC held {direct}/{total}. GPC+ held {hybrid}/{total} using physical rollouts. "
            f"PO-MPC held {model}/{total} using learned-model rollouts."
        )
    if (out / "studies/walker.json").is_file():
        study = json.loads((out / "studies/walker.json").read_text())
        methods = study["methods"]
        text += (
            f' The {len(methods)} planar walker controllers in the paired study use '
            f'{len(study["seeds"])} tuning and {len(study["holdout"])} held-out starts. '
            "Search methods score 128 trajectories per decision. "
        )
        if "gpc" in methods:
            text += ("Direct GPC generates one plan per decision. PO-MPC scores its candidates "
                     "in the learned model. Smooth, Tube and Robust MPPI use part of the budget to select a warm start before the native update. The tracking graphs score posture and body motion "
                     "at control knots. ")
        text += (
            "The batched MuJoCo searches penalize height and tilt excursions along each simulated path. "
            "Evaluation uses the released objective and a two-second hold test of height, tilt and speed."
        )
    if (out / "studies/humanoid.json").is_file():
        text += " The humanoid uses 15 paired starts for all planners, with one direct plan or 32 search trajectories per decision."
    if (out / task_study("crane")).is_file():
        text += " The crane uses 15 paired targets for all planners, with one direct flow plan or 128 search trajectories per decision."
    if (out / "studies/pendulum_feedback.json").exists():
        text += " Tube and Robust MPPI use iLQR feedback on the inverted pendulum."
    return text


def crane_holds(out):
    path = out / task_study("crane")
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    near = {int(s) for s, target in study["targets"].items() if target["static_distance"] <= 0.15}
    parts = []
    for name, seeds in (("Tuning", study["seeds"]), ("Held-out", study["holdout"])):
        distances = ", ".join(f'{s} ({study["targets"][str(s)]["static_distance"]:.2f} m)' for s in seeds)
        parts.append(f"<p>{name} starts and estimated minimum static error in metres: {distances}.</p>")
    rows = []
    for m, trials in study["results"].items():
        counts = []
        for group in (study["seeds"], study["holdout"], near):
            holds = sum(r["held"] for r in trials if r["seed"] in group)
            counts.append(f"<td>{holds}/{len(group)}</td>" if group else "<td>—</td>")
        rows.append(f'<tr><th scope="row">{METHOD_NAMES[m]}</th>' + "".join(counts) + "</tr>")
    ablations = json.loads((out / "studies/crane/training/ablations.json").read_text())
    return (
        '<details id="crane-holds"><summary>Luffing crane target reach and settling</summary>'
        f'<p>Of the {len(study["targets"])} sampled targets, {len(near)} lie within 0.15 m of a '
        'free-hanging equilibrium. The main results include every sampled target. '
        'The last column gives the success rate on targets within this static tolerance. '
        'The estimate assumes a vertical cable and payload, gravity-loaded servos, and the actuator limits. '
        'A moving payload can swing beyond this static workspace. A hold requires distance ≤ 0.15 m '
        'and speed ≤ 0.25 m/s at every tick of the final two seconds.</p>'
        '<div class="scroll"><table><thead><tr><th>Controller</th><th>Tuning</th><th>Held-out</th>'
        '<th>Within static tolerance</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
        f'<p>The fixed equilibrium command alone held {sum(ablations["static_command"].values())}/{len(study["targets"])}. '
        f'The local LQR teacher alone held {sum(ablations["swing_lqr"].values())}/{len(study["targets"])}. '
        'Direct GPC learned from this teacher offline. GPC+ scores 128 candidate plans in MuJoCo, '
        'and PO-MPC scores 128 corrections around the flow in its learned model.</p>' +
        "".join(parts) + '</details>'
    )


def humanoid_holds(out):
    path = out / "studies/humanoid.json"
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    rows = []
    for m, trials in study["results"].items():
        cells = []
        for group in (study["seeds"], study["holdout"]):
            n = sum(r["held"] for r in trials if r["seed"] in group)
            cells.append(f"<td>{n}/{len(group)}</td>")
        cells.extend((f'<td>{median(r["min_height"] for r in trials):.2f}</td>',
                      f'<td>{median(r["max_tilt"] for r in trials):.1f}</td>'))
        rows.append(f'<tr><th scope="row">{METHOD_NAMES[m]}</th>' + ''.join(cells) + '</tr>')
    feedback = json.loads((out / "studies/humanoid/training/balance-holds.json").read_text())
    profile = study.get("profiles", {}).get("gpc")
    if profile in ("iterative", "iterative_20s"):
        training = (
            "The same iteratively trained flow supplies direct GPC and the 16 policy proposals "
            "in GPC+. GPC+ also tests 16 local proposals. During training, the upright-sensitive "
            "cost ranks local and flow proposals to produce the next round of training targets. "
            "PO-MPC uses its separately fitted demonstration policy."
        )
        if profile == "iterative_20s":
            fit = json.loads((out / "studies/humanoid" / profile / "training/gpc.json").read_text())
            episodes = list(fit["collection_holds"].values())
            reached = sum(e["longest_hold_ticks"] >= 100 for e in episodes)
            final = sum(e["final_hold"] for e in episodes)
            training += (
                f" Of {len(episodes)} twenty-second training episodes at 50 Hz, "
                f"{reached} achieved a continuous two-second hold and {final} held through the final window."
            )
    else:
        training = "The learned policies use independent MPPI recovery demonstrations."
    return (
        '<details id="humanoid-holds"><summary>Humanoid stand-up and balance</summary>'
        '<p>A full hold requires the torso IMU to stay at least 0.8 m high and within 25° of upright '
        'for the final 100 feedback ticks. Height and tilt describe the median across starts of each '
        'episode’s lowest height and largest tilt in this window.</p>'
        '<div class="scroll"><table><thead><tr><th>Controller</th><th>Tuning</th><th>Held-out</th>'
        '<th>Min height (m)</th><th>Max tilt (°)</th></tr></thead><tbody>' + ''.join(rows) +
        '</tbody></table></div>'
        f'<p>The stance feedback acting alone held {sum(feedback.values())}/{len(feedback)} starts. '
        'The twelve sampling planners spend 32 physical rollouts per decision. Near standing, they '
        f'center exploration on joint-angle and ankle feedback. {training} '
        'All methods execute on the same 50 Hz plant and are scored '
        'with the released running cost.</p></details>'
    )


def walker_learning_note(directory):
    path = directory / "studies/walker/training/gpc.json"
    if path.is_file() and json.loads(path.read_text()).get("walker_profile") == "td3_encoder":
        return (" On the walker, GPC uses an observation encoder trained by TD3. PO-MPC searches "
                "around the same flow. GPC+ uses a separately trained flow.")
    return ""


def walker_holds(out):
    """Separate profile tuning, paired holdout starts and sustained repeatability."""
    path = out / "studies/walker.json"
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    tuning, holdout = set(study["seeds"]), set(study["holdout"])
    lines = []
    for method in study["methods"]:
        rows = study["results"][method]
        groups = [[r for r in rows if r["seed"] in seeds] for seeds in (tuning, holdout)]
        holds = [f'{sum(r["held"] for r in group)}/{len(group)}' for group in groups]
        windows = sum(r["late_windows"] for r in groups[1])
        lines.append(
            f'<tr><th scope="row">{METHOD_NAMES[method]}</th>'
            f'<td>{holds[0]}</td><td>{holds[1]}</td><td>{windows}/{5*len(holdout)}</td></tr>'
        )
    ablations = out / "studies/walker/training/ablation-holds.json"
    comparison = ""
    if ablations.is_file():
        trials = json.loads(ablations.read_text())
        def counts(method):
            results = trials[method]
            return f"{sum(results.values())}/{len(results)}"
        if "td3_teacher" in trials:
            comparison = (
                f"<p>The TD3 teacher alone held {counts('td3_teacher')} starts. A native flow fitted "
                f"to the same targets with raw observations held {counts('raw_flow')}. "
                "The ranked GPC flow uses the frozen teacher’s observation encoder and generates "
                "all four control knots. PO-MPC searches for a bounded correction around that flow.</p>"
            )
            failure_rows = []
            for method in ("gpc", "po_mpc"):
                for r in study["results"][method]:
                    if r["held"] or "first_low_height_s" not in r:
                        continue
                    first = r["first_low_height_s"]
                    crossing = "Never" if first is None else f"{first:.2f}"
                    failure_rows.append(
                        f'<tr><th scope="row">{METHOD_NAMES[method]}</th><td>{r["seed"]}</td>'
                        f'<td>{crossing}</td><td>{r["final_min_height"]:.2f}</td>'
                        f'<td>{r["final_max_pitch_deg"]:.1f}</td><td>{r["final_mean_speed"]:.2f}</td></tr>'
                    )
            if failure_rows:
                comparison += (
                    '<p>For missed holds, the first crossing below 0.65 m identifies when the torso '
                    'dropped. The remaining columns describe the final two seconds. A hold requires '
                    'at least 0.9 m height, at most 30° tilt and mean speed from 1.2 to 1.8 m/s.</p>'
                    '<div class="scroll"><table><thead><tr><th>Controller</th><th>Start</th>'
                    '<th>First below 0.65 m (s)</th><th>Min height (m)</th><th>Max tilt (°)</th>'
                    '<th>Mean speed (m/s)</th></tr></thead><tbody>' + ''.join(failure_rows) + '</tbody></table></div>'
                )
    return (
        '<details id="walker-holds"><summary>Planar walker success by evaluation group</summary>'
        '<p>The first two columns count starts that meet the final two-second walking criterion. '
        'The last counts all five nonoverlapping two-second windows from 10 to 20 seconds '
        'on the held-out starts.</p><div class="scroll"><table><thead><tr><th>Controller</th>'
        '<th>Tuning starts</th><th>Held-out starts</th><th>Held-out windows</th>'
        '</tr></thead><tbody>' + ''.join(lines) + '</tbody></table></div>' + comparison + '</details>'
    )


def cart_pole_finding(out, rows):
    """Report final holds on paired starts and keep extra confirmation seeds separate."""
    manifest = out / "studies/mppi_temperature.json"
    if not (out / "studies/mppi_variants.json").is_file():
        return ""
    groups = {}
    for r in rows:
        if r["task"] == "cart_pole":
            groups.setdefault(r["method"], []).append(r["held"])
    winners = [METHOD_NAMES[m] for m, holds in groups.items() if all(holds)]
    result = (
        f"<strong>{len(winners)} controllers held the single cart-pole goal on every paired start</strong> "
        f"({', '.join(winners)})."
    )
    temperature = json.loads(manifest.read_text())
    extra = set(temperature["fresh"] + temperature["confirmation"])
    trials = [
        r
        for r in temperature["rows"]
        if r["beta"] == temperature["colder"] and r["seed"] in extra
    ]
    if sorted(r["seed"] for r in trials) != sorted(extra):
        raise ValueError("Incomplete vanilla MPPI confirmation group")
    return f"<p>{result} Vanilla MPPI also held {sum(r['held'] for r in trials)}/{len(trials)} additional starts outside the ranked comparison.</p>"


def goal_criteria(settings):
    items = "".join(
        f"<li><b>{TASK_NAMES[t]}.</b> {CRITERIA[t]}</li>" for t in settings["tasks"]
    )
    return f"<details><summary>Physical success criteria</summary><p>Evaluate the final {HOLD_SECONDS:g} seconds of each episode.</p><ul>{items}</ul></details>"
