"""Render the first evaluation seed from each task and controller for the report."""

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tasks import MOCAP, PHYS, Task
from reports.results import recordings

WIDTH, HEIGHT, FPS = 384, 240, 10


def camera_for(task):
    """Use a shared view across all controllers on a given task."""
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(task.model, camera)
    if task.task_id == "push_t":
        camera.distance = 0.35
        camera.elevation = -70
        camera.lookat[:] = [0.02, 0.02, 0.0]
    elif task.task_id == "double_cart_pole":
        camera.distance *= 0.72
        camera.lookat[2] = 1.7
    elif task.task_id == "walker":
        camera.distance *= 0.75
    return camera


def render_clip(task, record, target, renderer, ffmpeg):
    actions = np.asarray(record["controls"])
    costs = np.asarray(record["costs"])
    dt = record["tick_dt"]
    nframes = round(len(actions) * dt * FPS)
    if not nframes:
        raise ValueError("The episode is shorter than one video frame")
    # Frame zero shows the common initial condition; each frame represents [t, t+1/fps).
    frame_ticks = np.rint(np.arange(nframes) / (FPS * dt)).astype(int)
    state = task.reset(record["seed"])
    display = mujoco.MjData(task.model)
    camera = camera_for(task)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".{os.getpid()}.mp4")
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "24",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        tick = 0
        for frame_tick in frame_ticks:
            while tick < frame_tick:
                state = task.step(state, actions[tick], dt)
                if not np.isclose(
                    task.cost(state, actions[tick]), costs[tick], rtol=1e-9, atol=1e-9
                ):
                    raise ValueError(f"Recorded trajectory diverged at tick {tick}")
                tick += 1
            mujoco.mj_setState(task.model, display, state[: task.nphysics], PHYS)
            if task.nmocap:
                mujoco.mj_setState(
                    task.model,
                    display,
                    state[task.nphysics : task.nphysics + task.nmocap],
                    MOCAP,
                )
            mujoco.mj_forward(task.model, display)
            if task.task_id == "walker":
                camera.lookat[0] = display.body("torso").xpos[0]
            elif task.task_id in ("cart_pole", "double_cart_pole"):
                camera.lookat[0] = display.qpos[0]
            elif task.task_id == "push_t":
                block = display.body("block").xpos[:2]
                goal = display.body("goal").xpos[:2]
                camera.lookat[:2] = (block + goal) / 2
                camera.distance = max(0.31, 1.7 * (np.linalg.norm(block - goal) + 0.07))
            if task.task_id == "humanoid":
                camera.lookat[:2] = display.qpos[:2]
            renderer.update_scene(display, camera=camera)
            process.stdin.write(renderer.render().tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"FFmpeg failed while encoding {target}")
        temporary.replace(target)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        with suppress(BrokenPipeError):
            process.stdin.close()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument(
        "--force", action="store_true", help="Regenerate existing videos."
    )
    parser.add_argument(
        "--existing",
        action="store_true",
        help="Render only the episodes already available while a run is in progress.",
    )
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))
    settings = json.loads((args.out / "run.json").read_text())["settings"]
    seed = settings["seeds"][0]
    selected = recordings(args.out, settings)
    for task_id in args.tasks or settings["tasks"]:
        task = Task(task_id, seed)
        with mujoco.Renderer(task.model, height=HEIGHT, width=WIDTH) as renderer:
            for method in args.methods or settings["methods"]:
                source = selected[task_id, method]
                episode = args.out / source.directory / f"{method}-{seed}.json"
                target = args.out / source.movie
                if (target.is_file() and not args.force) or (
                    args.existing and not episode.is_file()
                ):
                    continue
                render_clip(
                    task, json.loads(episode.read_text()), target, renderer, ffmpeg
                )
                print(target, flush=True)


if __name__ == "__main__":
    main()
