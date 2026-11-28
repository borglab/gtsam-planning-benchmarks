"""Fetch and verify the two paper-release repositories (including G1 meshes)."""

import fcntl
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
PINS = {
    "gpc": (
        "https://github.com/vincekurtz/gpc.git",
        "85712bbe4faa178a8d54fa48908db0c92ca2cd6d",
    ),
    "hydrax": (
        "https://github.com/vincekurtz/hydrax.git",
        "137590d69da97a0b7debc4fc32f4727a4dc2bcdf",
    ),
}
# Content-addresses all seven XML scenes, includes, textures and Unitree's mesh files.
MODELS_TREE = "6b7cc63bf7877e2a269aa777e3127af187daf9f8"


def _git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def ensure_assets():
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "asset-setup.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, (url, revision) in PINS.items():
            dest = CACHE / name
            if not (dest / ".git").is_dir():
                dest.mkdir(exist_ok=True)
                _git(dest, "init", "-q")
                _git(dest, "remote", "add", "origin", url)
            try:
                head = _git(dest, "rev-parse", "--verify", "HEAD")
            except subprocess.CalledProcessError:
                head = None
            if head != revision:
                if head is not None:
                    raise RuntimeError(
                        f"{dest} must be at pinned commit {revision}; found {head}"
                    )
                _git(dest, "fetch", "--quiet", "--depth=1", "origin", revision)
                _git(dest, "checkout", "--quiet", "--detach", revision)
            if _git(dest, "status", "--porcelain", "--untracked-files=no"):
                raise RuntimeError(
                    f"Tracked paper source or assets were modified in {dest}"
                )
        if _git(CACHE / "hydrax", "rev-parse", "HEAD:hydrax/models") != MODELS_TREE:
            raise RuntimeError("Hydrax model tree failed its content-hash check")
    return CACHE / "hydrax" / "hydrax" / "models"


def model_path(task_id):
    """Return the pinned standalone scene path for rendering (assets are locked on fetch)."""
    model_name = {"push_t": "pusht", "humanoid": "g1"}.get(task_id, task_id)
    return ensure_assets() / model_name / "scene.xml"


if __name__ == "__main__":
    print(ensure_assets())
