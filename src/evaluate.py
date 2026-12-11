"""Evaluate saved probabilities on the TEST set using post-processing values fixed on VAL.
  python evaluate.py --name unet_final_s0 --runs runs/unet_final_s0 --pp runs/unet_final_s0/pp.json --tta 1
  --runs with several dirs = probability-averaging ensemble."""
import argparse, json, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from data import load_split
from metrics import compute_metrics, postprocess

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--group", default=None); ap.add_argument("--pp", default=None, help="pp.json from agent, else defaults")
ap.add_argument("--tta", type=int, default=0); ap.add_argument("--figs", type=int, default=0)
a = ap.parse_args()

sfx = "_tta" if a.tta else ""
load = lambda split: np.mean([np.load(Path(r) / f"{split}_probs{sfx}.npy").astype(np.float32) for r in a.runs], 0)
vp, tp = load("val"), load("test")
size = tp.shape[1]; _, vm = load_split("val", size); xte, tm = load_split("test", size)
pp = json.loads(Path(a.pp).read_text())["params"] if a.pp else dict(thr=0.5, min_area=0, fill_holes=False, keep_largest=False)
fix = lambda p: postprocess(p, pp["thr"], pp["min_area"], pp["fill_holes"], pp["keep_largest"])
vpred, tpred = fix(vp), fix(tp)
res = dict(name=a.name, group=a.group or re.sub(r"_s\d+$", "", a.name), runs=a.runs, tta=a.tta, post=pp,
           val=compute_metrics(vpred, vm), test=compute_metrics(tpred, tm))
cfg = Path(a.runs[0]) / "config.json"
if cfg.exists():
    c = json.loads(cfg.read_text())
    res["params_total"], res["params_trainable"] = c.get("params_total"), c.get("params_trainable")
    res["train_time_per_epoch"] = c.get("train_time_per_epoch")
Path("results").mkdir(exist_ok=True); Path(f"results/{a.name}.json").write_text(json.dumps(res, indent=1))
t = res["test"]; print(a.name, {k: round(v, 4) for k, v in t.items() if k != "confusion"})

if a.figs:   # error analysis (reporting only - nothing is selected from test)
    cm = np.array(t["confusion"], float); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.2)); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j, i, f"{cmn[i,j]:.3f}\n({int(cm[i,j]):,})", ha="center", va="center", fontsize=8)
    ax.set_xticks([0, 1], ["bg", "polyp"]); ax.set_yticks([0, 1], ["bg", "polyp"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); plt.tight_layout(); plt.savefig(f"results/{a.name}_confusion.png", dpi=150)
    inter = (tpred & tm.astype(bool)).sum((1, 2)); den = tpred.sum((1, 2)) + tm.sum((1, 2))
    dice = 2 * inter / np.maximum(den, 1); worst = np.argsort(dice)[:6]
    fig, axs = plt.subplots(3, 6, figsize=(14, 7))
    for k, i in enumerate(worst):
        axs[0, k].imshow(xte[i]); axs[0, k].set_title(f"#{i} Dice {dice[i]:.2f}", fontsize=8)
        axs[1, k].imshow(tm[i], cmap="gray"); axs[2, k].imshow(tpred[i], cmap="gray")
    for r, n in enumerate(["image", "ground truth", "prediction"]): axs[r, 0].set_ylabel(n)
    for ax in axs.ravel(): ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(f"results/{a.name}_failures.png", dpi=120)
