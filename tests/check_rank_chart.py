"""Run against a generated report with py312, Playwright, and Chromium installed."""

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def check_rank_chart(report):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("CHROME_BIN")
        )
        page = browser.new_page(device_scale_factor=2)
        # Serve the pinned CDN request from the installed Plotly package during offline QA.
        from plotly.offline import get_plotlyjs, get_plotlyjs_version

        page.route(
            f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js",
            lambda route: route.fulfill(
                content_type="application/javascript", body=get_plotlyjs()
            ),
        )
        page.goto(report.as_uri(), wait_until="domcontentloaded")
        methods_link = page.get_by_role(
            "link", name="Benchmark implementation and conventions"
        )
        assert (report.parent / methods_link.get_attribute("href")).is_file()
        matrix = page.locator("#matrix")
        cells = matrix.locator(".heatmaplayer text")
        cells.first.wait_for()
        methods = page.locator("#curveA option").count()
        tasks = page.locator("#task option").count()

        # The original failure appeared only after consecutive responsive resizes.
        for width in (1420, 395, 1028, 320, 1420):
            page.set_viewport_size({"width": width, "height": 850})
            matrix.evaluate("host => Plotly.Plots.resize(host)")
            labels = matrix.locator(".yaxislayer-above .ytick text")
            bounds = labels.evaluate_all(
                """labels => labels.map(label => {
                const {top, bottom} = label.getBoundingClientRect();
                return [top, bottom];
            })"""
            )
            bounds.sort()
            assert len(bounds) == methods, f"Missing row labels at {width}px"
            assert all(
                a[1] <= b[0] for a, b in zip(bounds, bounds[1:])
            ), f"Overlapping row labels at {width}px"
            assert cells.count() == methods * tasks, f"Missing ranks at {width}px"
        browser.close()


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "results" / "index.html"
    check_rank_chart(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else default)
