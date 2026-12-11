"""Collect results/*.json into markdown tables (mean +- std over seeds when a group has several)."""
import json, glob, re
import numpy as np, pandas as pd
KEYS = ["mIoU", "mDice", "mPrecision", "mRecall", "PixelAcc", "IoU_background", "IoU_polyp",
        "fg_IoU", "fg_F1", "fg_Precision", "fg_Recall", "BoundaryF1", "HD95"]
rows = [json.load(open(f)) for f in sorted(glob.glob("results/*.json")) if "complexity" not in f and "dataset_stats" not in f]
groups = {}
for r in rows: groups.setdefault(re.sub(r"_s\d+$", "", r["name"]), []).append(r)
out = []
for g, rs in groups.items():
    d = {"config": g, "n_runs": len(rs)}
    for k in KEYS:
        v = np.array([r["test"][k] for r in rs])
        d[k] = f"{v.mean():.4f} ± {v.std():.4f}" if len(rs) > 1 else f"{v[0]:.4f}"
    t = [r.get("train_time_per_epoch") for r in rs if r.get("train_time_per_epoch")]
    d["s/epoch"] = f"{np.mean(t):.0f}" if t else "-"
    out.append(d)
df = pd.DataFrame(out); md = df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)
open("results/summary.md", "w").write(md); print(md)
