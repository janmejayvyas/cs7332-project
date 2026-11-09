"""Download the authors' two repositories at pinned commits into data/raw/ and record the software.

- Higher-Order-Homophily-Simplicial-Complexes (PNAS 2024): code, data and published results;
- SimplicialHomophily (2022): coauth-dblp labels that line up with its events, and soc-flickr.
Each repository is cloned once and checked out at its commit; a rerun only checks the commit.
Versions of Python, the packages, CUDA and the hardware go to results/env.txt.
"""
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from homophily import data

REPOS = {"Higher-Order-Homophily-Simplicial-Complexes": "e0ce2543eb106f28862b58e980a39c3b17ab075d",
         "SimplicialHomophily": "0f7bd0005b05b186f99deed376b0e0457128eda9"}


def git(*args, cwd=None):
    """Run a git command and return its output."""
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def fetch(name, commit):
    """Clone github.com/arnabsarker/<name> into data/raw/<name> at the pinned commit."""
    path = data.ROOT / "data" / "raw" / name
    if not path.exists():
        git("clone", "--quiet", f"https://github.com/arnabsarker/{name}", str(path))
        git("checkout", "--quiet", commit, cwd=path)
    head = git("rev-parse", "HEAD", cwd=path)
    assert head == commit, f"{name}: HEAD {head} is not the pinned commit {commit}"
    print(f"{name}: {head}")


def write_env():
    """Python, package, CUDA and hardware versions, written to results/env.txt."""
    import torch

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    lines = [f"date_utc: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}", f"platform: {platform.platform()}",
             f"cpus: {os.cpu_count()}", f"gpu: {gpu}", f"python: {platform.python_version()} ({sys.prefix})"]
    for pkg in ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "torch", "torch-geometric", "nbconvert", "pytest"]:
        lines.append(f"{pkg}: {version(pkg)}")
    lines += [f"torch_cuda: {torch.version.cuda}", f"cudnn: {torch.backends.cudnn.version()}"]
    lines += [f"data/raw/{name}: {commit}" for name, commit in REPOS.items()]
    data.RESULTS.mkdir(exist_ok=True)
    (data.RESULTS / "env.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    (data.ROOT / "data" / "raw").mkdir(parents=True, exist_ok=True)
    for name, commit in REPOS.items():
        fetch(name, commit)
    write_env()
