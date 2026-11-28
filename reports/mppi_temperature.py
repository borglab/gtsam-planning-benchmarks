"""Report the cart-pole MPPI temperature sweep. See LICENSE for details.

Authors: Frank Dellaert and Akash Ratheesh.
"""

import json
from statistics import median

import numpy as np


def weight_plot(directory, selected, seed):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.16)
    for beta, color in ((1, "#6677a1"), (selected, "#00735e")):
        row = json.loads(
            (directory / str(beta) / "cart_pole" / f"MPPI-{seed}.json").read_text()
        )
        stats = row["stats"]
        weights = np.sort(stats["initial_weights"])[::-1]
        for panel, (x, y) in enumerate(
            (
                (np.arange(1, len(weights) + 1), np.cumsum(weights)),
                (
                    np.arange(stats["decisions"]) * row["decision_dt"],
                    stats["effective_samples"],
                ),
            ),
            1,
        ):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    line_color=color,
                    name=f"β = {beta}",
                    legendgroup=str(beta),
                    showlegend=panel == 1,
                ),
                row=panel,
                col=1,
            )
    fig.update_xaxes(
        title_text="Cheapest trajectories included at the first decision", row=1, col=1
    )
    fig.update_yaxes(title_text="Cumulative weight", tickformat=".0%", row=1, col=1)
    fig.update_xaxes(title_text="Closed-loop time (s)", row=2, col=1)
    fig.update_yaxes(
        title_text="Effective samples (log scale)", type="log", row=2, col=1
    )
    fig.update_layout(
        template="plotly_white",
        height=680,
        title=f"MPPI weights on cart-pole · seed {seed}",
    )
    fig.write_html(
        directory / "weights.html", include_plotlyjs="cdn", config={"responsive": True}
    )


def section(directory, detailed):
    path = directory / "studies" / "mppi_temperature.json"
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    selected, rows = study["selected"], study["rows"]
    tuning = [r for r in rows if r["seed"] in study["original"]]
    colder = study["colder"]
    cold_rows = [r for r in rows if r["beta"] == colder]

    def held(group, key="held"):
        return f"{sum(r[key] for r in group)}/{len(group)}"

    def table_row(beta):
        group = [r for r in tuning if r["beta"] == beta]
        return (
            f"<tr><th>{beta}</th><td>{held(group, 'held10')}</td><td>{held(group)}</td>"
            f"<td>{median(r['swing_ess'] for r in group):.1f}</td>"
            f"<td>{median(r['balance_ess'] for r in group):.1f}</td></tr>"
        )

    paired_seeds = study["original"] + study["paired"]

    def validation_row(beta):
        group = [r for r in rows if r["beta"] == beta]
        cells = []
        for seeds in (paired_seeds, study["fresh"], study["confirmation"]):
            trials = [r for r in group if r["seed"] in seeds]
            cells.append(held(trials) if trials else "—")
        return (
            "<tr><th>"
            + str(beta)
            + "</th>"
            + "".join(f"<td>{c}</td>" for c in cells)
            + "</tr>"
        )

    paired = [r for r in cold_rows if r["seed"] in paired_seeds]
    confirmation = [r for r in cold_rows if r["seed"] in study["confirmation"]]
    shared = json.loads((path.parent / "cart_pole_planners.json").read_text())
    predictive = [
        r
        for r in shared["rows"]
        if r["method"] == "PredictiveSampling" and r["seed"] in paired_seeds
    ]

    seed = study["original"][1]
    example = next(r for r in tuning if r["seed"] == seed and r["beta"] == 1)
    cold_example = next(r for r in cold_rows if r["seed"] == seed)
    links = ""
    if detailed:
        target = path.with_suffix("")
        weight_plot(target, colder, seed)
        links = '<p><a href="studies/mppi_temperature/weights.html">Inspect the first-batch weights and closed-loop effective sample size</a> (interactive charts require an internet connection).'
        if (target / "tuned.mp4").is_file() and (
            directory / "studies/cart_pole_planners/MPPI.mp4"
        ).is_file():
            links += f' Compare the same start on video at <a href="studies/cart_pole_planners/MPPI.mp4">the default temperature</a> and <a href="studies/mppi_temperature/tuned.mp4">β = {colder}</a>.'
        links += "</p>"
    return f"""<section id="mppi-temperature"><h2>MPPI temperature on the single cart-pole</h2>
<p>Vanilla MPPI with fixed inverse temperature β = {colder} held the goal at 20 seconds on <strong>{held(paired)} paired starts</strong> and <strong>{held(confirmation)} independent confirmation starts</strong>. The preceding comparison used β = 1. Both settings use 128 Gaussian rollouts per decision, the same running and terminal costs, warm start and exploration scale.</p>
<p>MPPI weights each trajectory by exp(−β times its normalized excess cost) and averages the controls. The cost scale is the 85th–15th percentile spread of eight initial calibration costs (with a numerical floor). If that scale is S, the temperature in physical cost units is S/β. On seed {seed}, the best first command was {example['initial_best_action']:+.3f} in normalized actuator units. With β = 1 that trajectory received {example['initial_best_weight']:.1%} of the weight and the applied command was {example['initial_action']:+.3f}. At β = {colder} the applied command was {cold_example['initial_action']:+.3f} on the same batch. Predictive sampling selects the lowest-cost sequence and reserves one slot for the incumbent. MPPI drew all 128 candidates throughout the sweep.</p>
<div class="scroll"><table><caption>Five tuning starts. Effective sample size is 1/Σw² for normalized weights. A value of 1 indicates one dominant trajectory and 128 indicates uniform weights. Effective sample sizes are medians of the five within-episode medians.</caption>
<thead><tr><th>Inverse temperature β</th><th>Held at 10 s</th><th>Held at 20 s</th><th>Effective samples, 0–2 s</th><th>Effective samples, 18–20 s</th></tr></thead>
<tbody>{''.join(table_row(b) for b in study["betas"])}</tbody></table></div>
<p>β = {selected} was the warmest tested setting to pass both checkpoints on all five tuning starts. After validating it on the additional starts, the colder follow-up (β = {colder}) repeated those trials and ran ten independent confirmation starts. Each hold uses the same four physical limits over two continuous seconds.</p>
<div class="scroll"><table><caption>Holds at 20 seconds with fixed inverse temperature. The 15 paired starts include the five tuning starts. A dash indicates an untested group.</caption><thead><tr><th>β</th><th>Paired 15</th><th>Fresh 301–310</th><th>Confirmation 401–410</th></tr></thead><tbody>{''.join(validation_row(b) for b in dict.fromkeys((selected, colder)))}</tbody></table></div><p>Near balance, the median effective sample size for β = {colder} was {median(r["balance_ess"] for r in paired):.1f} over the final two seconds on the paired starts. The median peak cart displacement in that window was {100 * median(r["peaks"][0] for r in paired):.1f} cm for MPPI and {100 * median(r["peaks"][0] for r in predictive):.2f} cm for predictive sampling, against the 25 cm limit.</p>{links}</section>{variant_section(directory, detailed)}"""


def variant_section(directory, detailed):
    from benchmark import METHOD_NAMES

    path = directory / "studies" / "mppi_variants.json"
    if not path.is_file():
        return ""
    study = json.loads(path.read_text())
    baseline = json.loads((path.parent / "cart_pole_planners.json").read_text())
    beta, seeds = study["beta"], study["seeds"]

    def summarize(rows):
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError("Incomplete paired MPPI variant study")
        return (
            sum(r["held10"] for r in rows),
            sum(r["held"] for r in rows),
            median(r["mean_cost"] for r in rows),
        )

    results = []
    for method in dict.fromkeys(r["method"] for r in study["rows"]):
        _, original, _ = summarize(
            [r for r in baseline["rows"] if r["method"] == method]
        )
        early, final, cost = summarize(
            [r for r in study["rows"] if r["method"] == method]
        )
        results.append((method, original, early, final, cost))
    ranks = sorted({r[3] for r in results}, reverse=True)
    body = []
    for method, original, early, final, cost in sorted(
        results, key=lambda r: (-r[3], r[4])
    ):
        label = METHOD_NAMES[method]
        movie = f"studies/mppi_variants/{method}.mp4"
        if detailed and (directory / movie).is_file():
            label = f'<a href="{movie}" title="Play seed {seeds[0]}">{label}</a>'
        score = f"{final}/{len(seeds)}"
        if final == ranks[0]:
            score = f"<strong>{score}</strong>"
        elif final in ranks[1:2]:
            score = f"<u>{score}</u>"
        body.append(
            f"<tr><th>{label}</th><td>{original}/{len(seeds)}</td><td>{early}/{len(seeds)}</td><td>{score}</td><td>{cost:.4g}</td></tr>"
        )
    early, final, _ = summarize(study["cutoff_rows"])
    robust_misses = [
        r for r in study["rows"] if r["method"] == "RobustMPPI" and not r["held"]
    ]
    robust_note = ""
    if robust_misses:
        cart = sum(r["peaks"][0] > 0.25 or r["peaks"][2] > 0.5 for r in robust_misses)
        pole = sum(r["peaks"][1] > 15 for r in robust_misses)
        robust_note = f" Of the {len(robust_misses)} Robust MPPI misses at 20 s, {cart} exceeded a cart position or speed limit and {pole} exceeded the pole-angle limit."
    cutoff_movie = "studies/mppi_variants/tsallis_cutoff/TsallisMPPI.mp4"
    link = (
        f' <a href="{cutoff_movie}">Play the narrow-cutoff episode.</a>'
        if detailed and (directory / cutoff_movie).is_file()
        else ""
    )
    return f"""<section id="mppi-variants-temperature"><h2>Transfer of the cart-pole temperature to nine MPPI variants</h2>
<p>Each controller ran the same {len(seeds)} starts with inverse temperature β = {beta:,}, 128 search trajectories per 50 Hz decision and eight calibration trajectories per episode. All use the existing one-second horizon, warm start, noise schedule, and original variant settings.</p>
<div class="scroll"><table><caption>A hold requires two continuous seconds within the limits on cart position (0.25 m), pole angle (15°), cart speed (0.5 m/s) and pole speed (1 rad/s). Cost is the median episode mean running cost at the transferred temperature.</caption>
<thead><tr><th>Variant</th><th>β = 1 at 20 s</th><th>β = {beta:,} at 10 s</th><th>β = {beta:,} at 20 s</th><th>Cost</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>
<p>The motion-primitives controller uses β on its colored MPPI branch. Tube uses it in both updates. Robust also uses it to evaluate candidate reference states. Of its 128 trajectories, Robust uses 75 to score three possible references, 25 each for the nominal and feedback updates, and three to score the warm start and roll out the returned plans.{robust_note}</p>
<p>Tsallis weights in this configuration depend on the cost cutoff and shape. Its inverse temperature acts only on proposal log-weight offsets, which are zero here. The direct transfer reproduced every archived Tsallis action. In a separate run, reducing the cutoff from 2 to 2/{beta:,} at shape 2 held {early}/{len(seeds)} starts at 10 s and {final}/{len(seeds)} at 20 s.{link}</p></section>"""
