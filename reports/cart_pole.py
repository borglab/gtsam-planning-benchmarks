"""Show cart-pole trajectories and the effect of individual sampling changes.

Authors: Frank Dellaert and Akash Ratheesh. See LICENSE for details.
"""

import json
from statistics import median

import numpy as np

from reports.mppi_temperature import section as temperature_section


def section(directory, detailed=False):
    path = directory / "studies" / "cart_pole.json"
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    rows = []

    def summarize(profile, seeds, label):
        group = [
            r for r in study["rows"] if r["profile"] == profile and r["seed"] in seeds
        ]
        peaks = "".join(
            f"<td>{median(column):.3g}</td>"
            for column in zip(*(r["peaks"] for r in group))
        )
        p = study["profiles"][profile]
        rows.append(
            f'<tr><th>{label}</th><td>{p["samples"] // p["updates"]} × {p["updates"]}</td>'
            f'<td>{sum(r["held10"] for r in group)}/{len(group)}</td>'
            f'<td>{sum(r["held"] for r in group)}/{len(group)}</td>{peaks}</tr>'
        )

    for key, p in study["profiles"].items():
        summarize(key, study["seeds"], p["label"])
    for key, seeds in study["holdout"].items():
        summarize(key, seeds, study["profiles"][key]["label"] + ", new starts")
    tuned = [r for r in study["rows"] if r["profile"] == "stabilized"]
    passed = [r["settled_since"] for r in tuned if r["held"]]
    summary = f"{len(passed)} of {len(tuned)} starts held the goal at 20 seconds."
    if passed:
        summary += f" Among those starts, all four signals stayed within tolerance from {max(passed):.2f} seconds onward."
    chart = (
        '<p><a href="studies/cart_pole/trajectories.html">Explore trajectories and episode movies</a></p>'
        if detailed
        else ""
    )
    return f"""<section id="cart-pole-study"><h2>Stabilizing the single cart-pole</h2>
<p><strong>{summary}</strong> This profile uses 128 candidates, advances the warm start, and scales exploration.</p>
<p>The benchmark and the Hydrax cart-pole example use a one-second prediction horizon with ten constant-control
knots and 50 Hz feedback. The benchmark uses 16 candidates in each of two updates with Gaussian standard
deviation 0.35. The Hydrax example uses 128 in one update with standard deviation 0.3. The cost and actuator limits agree.</p>
<p>At 50 Hz only one fifth of a knot has elapsed at each decision. The benchmark reuses the same
warm-start knots. Advancing the warm start averages the remaining 80% of each knot with 20% of the following knot.
Scaling exploration multiplies the Gaussian standard deviation by the square root of the current zero-input
running cost, clipped to [0.01, 1]. This preserves wide search during swing-up and permits small corrections near balance.</p>
<div class="scroll"><table><caption>Holds over the preceding two seconds. Each peak is the median across starts of the
largest absolute error or speed in the final two seconds.</caption><thead><tr><th>Predictive sampling</th><th>Samples × updates</th>
<th>Held at 10 s</th><th>Held at 20 s</th><th>Cart (m)</th><th>Pole (°)</th><th>Cart (m/s)</th><th>Pole (rad/s)</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div><p>The first six rows use the same five starts.
Each new-start row uses ten additional seeds. The seven-task comparison above retains its original settings.</p>{chart}</section>{shared_planners(directory, detailed)}{temperature_section(directory, detailed)}"""


def trajectory_plot(directory):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    path = directory / "studies" / "cart_pole"
    study = json.loads((path.parent / "cart_pole.json").read_text())
    seeds = study["seeds"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035)
    profiles = ("benchmark", "hydrax", "stabilized")
    for seed in seeds:
        for key, color in zip(profiles, ("#8c4b40", "#6677a1", "#00735e")):
            r = json.loads(
                (
                    path / key / "cart_pole" / f"PredictiveSampling-{seed}.json"
                ).read_text()
            )
            obs = np.asarray(r["observations"])
            xs = (np.arange(len(obs)) + 1) * r["tick_dt"]
            angle = np.rad2deg(np.arctan2(-obs[:, 2], -obs[:, 1]))
            for i, ys in enumerate((obs[:, 0], angle, obs[:, 3], obs[:, 4]), 1):
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        name=study["profiles"][key]["label"],
                        line=dict(color=color, width=1.5),
                        legendgroup=key,
                        showlegend=i == 1,
                        visible=seed == seeds[0],
                    ),
                    row=i,
                    col=1,
                )
    for i, (label, tol) in enumerate(
        zip(
            (
                "Cart position (m)",
                "Pole error (°)",
                "Cart speed (m/s)",
                "Pole speed (rad/s)",
            ),
            (0.25, 15, 0.5, 1),
        ),
        1,
    ):
        fig.update_yaxes(title_text=label, row=i, col=1)
        fig.add_hrect(
            y0=-tol,
            y1=tol,
            line_width=0,
            fillcolor="#008965",
            opacity=0.12,
            row=i,
            col=1,
        )
    fig.update_xaxes(title_text="Simulated time (s)", row=4, col=1)
    fig.update_layout(
        template="plotly_white",
        height=900,
        margin=dict(t=90),
        legend=dict(orientation="h", y=1.07),
        updatemenus=[
            dict(
                x=1,
                y=1.11,
                buttons=[
                    dict(
                        label=f"Seed {s}",
                        method="update",
                        args=[
                            dict(
                                visible=[
                                    a == s
                                    for a in seeds
                                    for _ in range(4 * len(profiles))
                                ]
                            )
                        ],
                    )
                    for s in seeds
                ],
            )
        ],
    )
    graph = fig.to_html(
        full_html=False, include_plotlyjs="cdn", config={"responsive": True}
    )
    seed = seeds[0]
    clips = "".join(
        f'<figure><figcaption>{study["profiles"][k]["label"]} · seed {seed}</figcaption><video controls muted playsinline src="{k}.mp4"></video></figure>'
        for k in ("benchmark", "stabilized")
        if (path / f"{k}.mp4").is_file()
    )
    (path / "trajectories.html").write_text(
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Cart-pole trajectories</title>
<style>body{{font:16px/1.5 system-ui;margin:2rem auto;max-width:68rem;padding:0 1rem}}aside{{display:flex;flex-wrap:wrap;gap:1em}}figure{{margin:0}}video{{max-width:100%}}</style>
<h1>Cart-pole swing-up and balance</h1><p>Green bands show the four hold tolerances. A pass requires all four signals inside the bands from 18 to 20 seconds. Drag across that interval to zoom. Interactive charts require internet access.</p>{graph}<aside>{clips}</aside></html>"""
    )


def shared_planners(directory, detailed):
    """Summarize paired simulator and learned-model holds at the same online budget."""
    from benchmark import METHOD_NAMES
    from studies.settling import endpoint

    studies = directory / "studies"
    paths = [
        studies / name for name in ("cart_pole_planners.json", "cart_pole_learned.json")
    ]
    if not all(path.is_file() for path in paths):
        return ""
    classical, learned = (json.loads(path.read_text()) for path in paths)
    seeds, holdout = classical["seeds"], classical["holdout"]
    rows = classical["rows"] + learned["rows"]
    methods = {r["method"] for r in rows}
    if methods != METHOD_NAMES.keys() - {"gpc", "neutral"} or (seeds, holdout) != (
        learned["seeds"],
        learned["holdout"],
    ):
        raise ValueError(
            "The two cart-pole groups must cover all planners on identical starts"
        )

    def results(method):
        group = [r for r in rows if r["method"] == method]
        if sorted(r["seed"] for r in group) != sorted(seeds + holdout):
            raise ValueError(f"Incomplete paired results for {method}")
        return (
            sum(r["held10"] for r in group),
            sum(r["held"] for r in group if r["seed"] in seeds),
            sum(r["held"] for r in group if r["seed"] in holdout),
            median(r["mean_cost"] for r in group),
            sum(r["peaks"][1] <= 15 for r in group),
        )

    original = directory / "episodes" / "cart_pole"
    baseline_holds = sum(
        endpoint(json.loads((original / f"{method}-{seed}.json").read_text()), 20)
        for method in methods
        for seed in seeds
    )
    scores = {m: results(m) for m in methods}
    simulator = sorted(
        methods - {"po_mpc"}, key=lambda m: (-sum(scores[m][1:3]), scores[m][3])
    )
    ranks = sorted({sum(scores[m][1:3]) for m in simulator}, reverse=True)

    leaders = " and ".join(
        METHOD_NAMES[m] for m in simulator if sum(scores[m][1:3]) == ranks[0]
    )
    lead = f"{leaders} held the goal on {ranks[0]} of {len(seeds) + len(holdout)} starts at 20 seconds."

    def table_row(m):
        early, known, new, cost, upright = scores[m]
        total = known + new
        held = f"{total}/{len(seeds) + len(holdout)}"
        if m != "po_mpc":
            if total == ranks[0]:
                held = f"<strong>{held}</strong>"
            elif total in ranks[1:2]:
                held = f"<u>{held}</u>"
        label = METHOD_NAMES[m]
        movie = f"studies/cart_pole_planners/{m}.mp4"
        if detailed and (directory / movie).is_file():
            label = f'<a href="{movie}" title="Play seed {seeds[0]}">{label}</a>'
        return f"<tr><th>{label}</th><td>{early}</td><td>{known}/{len(seeds)}</td><td>{new}/{len(holdout)}</td><td>{held}</td><td>{upright}/{len(seeds) + len(holdout)}</td><td>{cost:.4g}</td></tr>"

    temperature_note = (
        '<p><a href="#mppi-temperature">MPPI temperature sweep on these same starts</a></p>'
        if (studies / "mppi_temperature.json").is_file()
        else ""
    )
    movie_note = (
        f"<p>Select a linked controller name to play its twenty-second episode on seed {seeds[0]}.</p>"
        if detailed
        and (studies / "cart_pole_planners" / "PredictiveSampling.mp4").is_file()
        else ""
    )
    return f"""<section id="cart-pole-planners"><h2>Which sampling planners hold the cart-pole?</h2>
<p>{lead}</p>
<p>Every decision advances the previous control sequence by 20 ms and sets the base scale for local perturbations between 0.3 during swing-up and 0.003 near balance. Each planner has one update and exactly 128 online trajectories. Learned proposals retain their trained distributions. In the original 32-rollout benchmark these same controllers held the goal at 20 s in {baseline_holds}/{len(methods) * len(seeds)} episodes on the five original starts.</p>{movie_note}
<div class="scroll"><table><caption>A hold requires two continuous seconds within all four limits: 0.25 m from center, 15° from upright, 0.5 m/s cart speed and 1 rad/s pole speed. Cost is the median episode mean running cost across 15 paired starts.</caption>
<thead><tr><th>Controller</th><th>Held at 10 s (of 15)</th><th>20 s · original</th><th>20 s · additional</th><th>20 s · all</th><th>Pole within 15° at 20 s</th><th>Cost</th></tr></thead>
<tbody><tr><th colspan="7">One-second MuJoCo trajectories · ten control knots</th></tr>
{''.join(table_row(m) for m in simulator)}<tr><th colspan="7">Learned-model trajectories · three 0.1 s knots plus terminal critic</th></tr>{table_row('po_mpc')}</tbody></table></div>
<p>Counts include reference selection and returned trajectories for planners that simulate them. The conventional planners also evaluate eight fixed control sequences once per episode to calibrate their cost scale. Tracking uses additional local dynamics steps. Wall time varies with the simulator, tracker and policy.</p>
<p>GPC+ uses 64 local and 64 flow candidates. PO-MPC uses 96 local and 32 actor candidates. Both reuse the training configuration of the seven-task evaluation and freeze their networks during testing. Direct GPC generates a single action sequence without online search.</p>{temperature_note}</section>"""
