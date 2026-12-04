"""Shared helpers for the Kaggle jobs (phase1 / phase2). Runs on a Kaggle GPU T4 x2 session."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = "https://github.com/invzble-z/K5-L3-Track4-DAY20-NguyenKhacBao-2A202604072-ModelTrainingOptimization.git"
LAB = Path("/tmp/lab")
OUT = Path("/kaggle/working")
DATA = "data/construction-ppe/data.yaml"
# Same for every run, so the only difference between runs is the technique under test.
COMMON = [f"data={DATA}", "epochs=30", "imgsz=640", "batch=16", "optimizer=AdamW", "lr0=0.002",
          "workers=2", "cache=ram"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], logfile: Path | None = None, check: bool = True) -> int:
    log("$ " + " ".join(cmd))
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with open(logfile, "w") as f:
            rc = subprocess.run(cmd, cwd=LAB, stdout=f, stderr=subprocess.STDOUT).returncode
        tail = logfile.read_text(errors="replace").splitlines()[-4:]
        print("    " + "\n    ".join(tail), flush=True)
    else:
        rc = subprocess.run(cmd, cwd=LAB).returncode
    if check and rc:
        raise SystemExit(f"command failed ({rc}): {' '.join(cmd)}")
    return rc


def setup(commit: str | None = None) -> None:
    if not LAB.exists():
        subprocess.run(["git", "clone", "-q", REPO, str(LAB)], check=True)
    if commit:
        subprocess.run(["git", "checkout", "-q", commit], cwd=LAB, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.226"], check=True)
    subprocess.run(["nvidia-smi"], check=False)
    py = sys.executable
    sh([py, "tools/prepare_data.py", "--source", "construction-ppe"], OUT / "logs" / "prepare_data.log")
    # Download the pretrained weights once, before parallel runs race for them.
    sh([py, "-c", "from ultralytics import YOLO; YOLO('yolo26n.pt')"])


def train(name: str, seed: int, device: int, extra: list[str] = (), flags: list[str] = ()) -> subprocess.Popen:
    cmd = [sys.executable, "tools/train.py", "--name", name, *flags, *COMMON, f"seed={seed}", f"device={device}",
           *extra]
    log(f"start {name} on GPU {device}: " + " ".join(cmd[2:]))
    f = open(OUT / "logs" / f"train_{name}.log", "w")
    return subprocess.Popen(cmd, cwd=LAB, stdout=f, stderr=subprocess.STDOUT)


def run_pairs(jobs: list[tuple]) -> None:
    """jobs: (name, seed, extra, flags). Two at a time, one per GPU."""
    queue = list(jobs)
    while queue:
        batch, queue = queue[:2], queue[2:]
        procs = [(j[0], train(j[0], j[1], dev, *j[2:])) for dev, j in enumerate(batch)]
        for name, p in procs:
            rc = p.wait()
            log(f"done {name} rc={rc}")
            tail = (OUT / "logs" / f"train_{name}.log").read_text(errors="replace").splitlines()[-3:]
            print("    " + "\n    ".join(tail), flush=True)


def evaluate(name: str, preview: bool = False) -> None:
    cmd = [sys.executable, "tools/evaluate.py", f"runs/{name}", "--data", DATA]
    if preview:
        cmd.append("--preview")
    sh(cmd, OUT / "logs" / f"eval_{name}.log")


def export() -> None:
    """Copy runs/ without weights (and the val preview images) into the Kaggle output."""
    dst = OUT / "runs"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(LAB / "runs", dst, ignore=shutil.ignore_patterns("weights", "*.pt"))
    shutil.copy2(LAB / DATA, OUT / "data.yaml")
    for split in ("train", "val", "test"):
        d = LAB / "data/construction-ppe/images" / split
        if d.is_dir():
            (OUT / f"split_{split}.txt").write_text("\n".join(sorted(p.name for p in d.iterdir())) + "\n")
    log("exported runs/ to /kaggle/working/runs")


def env() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)

# ---- phase 1: baseline on two seeds (one per GPU), val metrics, curves, val preview images ----
if __name__ == "__main__":
    env()
    setup()
    py = sys.executable
    run_pairs([("base_s0", 0, [], []), ("base_s1", 1, [], [])])
    evaluate("base_s0", preview=True)
    evaluate("base_s1")
    sh([py, "tools/plots.py", "runs/base_s0", "runs/base_s1"], OUT / "logs" / "plots_base.log")
    export()
