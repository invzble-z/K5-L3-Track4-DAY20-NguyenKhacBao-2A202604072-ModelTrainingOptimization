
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
