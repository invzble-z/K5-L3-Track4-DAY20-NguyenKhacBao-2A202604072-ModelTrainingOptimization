
# ---- phase 2: three techniques (seed 0), pick the winner on VAL, more seeds, paired comparison, threshold, test once ----
import glob
import json

# Each technique changes ONE thing versus the baseline (COMMON). Chosen after reading phase 1 curves.
TECHS = {
    # name: (extra key=value args, train.py flags)
    "yolo26s": (["model=yolo26s.pt"], []),           # H1: n underfits (losses still falling, no overfit)
    "wsd": ([], ["--schedule", "wsd", "--decay", "0.2"]),  # H2: linear decay lowers LR too early
    "img800": (["imgsz=800"], []),                   # H3: small people / no_* details lost at 640
}
RECALL_TARGET = 0.6  # threshold rule fixed before looking at the winner's curves


def import_phase1() -> None:
    hits = glob.glob("/kaggle/input/**/runs/base_s0/eval_val.json", recursive=True)
    if not hits:
        raise SystemExit("phase 1 output not found under /kaggle/input")
    src = Path(hits[0]).parents[1]
    log(f"phase 1 runs from {src}")
    (LAB / "runs").mkdir(exist_ok=True)
    for d in src.iterdir():
        if d.is_dir() and not (LAB / "runs" / d.name).exists():
            shutil.copytree(d, LAB / "runs" / d.name)


def val_metric(name: str, key: str = "map50_95") -> float:
    return json.loads((LAB / "runs" / name / "eval_val.json").read_text())[key]


if __name__ == "__main__":
    env()
    setup()
    import_phase1()
    py = sys.executable
    names = list(TECHS)
    # round 1 + 2: the three techniques on seed 0, plus the third baseline seed
    run_pairs([(f"{n}_s0", 0, *TECHS[n]) for n in names[:2]])
    for n in names[:2]:
        evaluate(f"{n}_s0")
    run_pairs([(f"{names[2]}_s0", 0, *TECHS[names[2]]), ("base_s2", 2, [], [])])
    evaluate(f"{names[2]}_s0")
    evaluate("base_s2")

    # pre-registered rule: the winner is the technique with the best val mAP50-95 on seed 0
    scores = {n: val_metric(f"{n}_s0") for n in names}
    log(f"seed-0 val mAP50-95: base {val_metric('base_s0'):.4f} | " + " | ".join(f"{k} {v:.4f}" for k, v in scores.items()))
    win = max(scores, key=scores.get)
    (OUT / "winner.txt").write_text(win + "\n")
    log(f"winner on val: {win}")

    # round 3: the winner on seeds 1 and 2
    run_pairs([(f"{win}_s1", 1, *TECHS[win]), (f"{win}_s2", 2, *TECHS[win])])
    evaluate(f"{win}_s1")
    evaluate(f"{win}_s2")

    for metric in ("map50_95", "recall", "map50", "precision"):
        sh([py, "tools/compare.py", "--a", "runs/base_s*", "--b", f"runs/{win}_s*", "--metric", metric],
           OUT / "logs" / f"compare_{metric}.log")
    for n in names:
        sh([py, "tools/plots.py", "runs/base_s0", f"runs/{n}_s0"], OUT / "logs" / f"plots_{n}.log")
    bars = [f"runs/base_s{s}" for s in range(3)] + [f"runs/{n}_s0" for n in names if n != win] \
        + [f"runs/{win}_s{s}" for s in range(3)]
    sh([py, "tools/plots.py", *bars, "--bars", "--out", "runs/val_bars.png"], OUT / "logs" / "plots_bars.log")

    final = f"{win}_s0"
    sh([py, "tools/calibrate.py", f"runs/{final}", "--rule", "recall", "--target", str(RECALL_TARGET)],
       OUT / "logs" / "calibrate.log")
    sh([py, "tools/calibrate.py", f"runs/base_s0", "--rule", "recall", "--target", str(RECALL_TARGET)],
       OUT / "logs" / "calibrate_base.log")
    # test: exactly once, final model + threshold locked on val
    sh([py, "tools/evaluate.py", f"runs/{final}", "--data", DATA, "--split", "test", "--final"],
       OUT / "logs" / "test.log")
    export()
