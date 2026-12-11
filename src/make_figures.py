"""Draws the report figures from results/*.json and logs/*.csv.  Run from the project root:
    python src/make_figures.py
Every bar/point is read from the saved result files, nothing is typed in by hand."""
import glob, json, os, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

OUT = Path("results/figures"); OUT.mkdir(parents=True, exist_ok=True)
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob("results/*.json")
     if not re.search("complexity|dataset_stats", f)}
T = lambda n, k="mIoU": R[n]["test"][k]
V = lambda n: R[n]["val"]["mIoU"]
C = {"unet": "#4C72B0", "segformer": "#DD8452", "ens": "#55A868"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
save = lambda name: (plt.tight_layout(), plt.savefig(OUT / name, dpi=200), plt.close())

# 1. traditional vs deep ----------------------------------------------------------------------
names = ["trad_otsu", "trad_kmeans", "trad_rf", "unet_base", "segformer_base"]
lab = ["Otsu", "K-means", "SLIC+RF", "U-Net", "SegFormer-B0"]
if all(n in R for n in names):
    plt.figure(figsize=(5, 3)); v = [T(n) for n in names]
    b = plt.bar(lab, v, color=["#999"] * 3 + [C["unet"], C["segformer"]])
    for r, x in zip(b, v): plt.text(r.get_x() + r.get_width() / 2, x + 0.01, f"{x:.3f}", ha="center")
    plt.ylabel("test mIoU"); plt.ylim(0, 1); plt.title("Classical baselines vs deep models (single run)"); save("fig_models.png")

# 2. individual losses ------------------------------------------------------------------------
L = ["bce", "dice", "focal", "tversky", "focal_tversky", "lovasz", "boundary"]
LL = ["BCE", "Dice", "Focal", "Tversky", "Focal-\nTversky", "Lovász", "Boundary"]
if all(f"unet_loss_{l}" in R for l in L):
    x = np.arange(len(L)); plt.figure(figsize=(7, 3))
    for i, m in enumerate(["unet", "segformer"]):
        plt.bar(x + (i - .5) * .38, [T(f"{m}_loss_{l}") for l in L], .38, label={"unet": "U-Net", "segformer": "SegFormer-B0"}[m], color=C[m])
    plt.xticks(x, LL); plt.ylabel("test mIoU"); plt.ylim(0.7, 0.9); plt.legend(frameon=False)
    plt.title("Individual loss functions (single run each)"); save("fig_losses.png")

# 3. final results, 3 seeds mean +- std --------------------------------------------------------
G = [("unet_final", "U-Net", C["unet"]), ("segformer_final", "SegFormer-B0", C["segformer"]), ("ensemble_final", "Ensemble", C["ens"])]
if all(f"{g}_s0" in R for g, _, _ in G):
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.8))
    for a, (k, t) in zip(ax, [("mIoU", "mIoU"), ("fg_F1", "foreground F1 (Dice)"), ("BoundaryF1", "Boundary F1 (2 px)")]):
        for i, (g, n, c) in enumerate(G):
            v = np.array([T(f"{g}_s{s}", k) for s in range(3)]); a.bar(i, v.mean(), yerr=v.std(), color=c, capsize=4)
            a.text(i, v.mean() + v.std() + 0.012, f"{v.mean():.3f}", ha="center")
        a.set_xticks(range(3), [n for _, n, _ in G], rotation=15); a.set_title(t); a.set_ylim(0.5, 1.0)
    plt.suptitle("Final models, test set, mean ± std over 3 seeds"); save("fig_final.png")

# 4. improvements (validation vs test) -----------------------------------------------------------
for m, nm in [("unet", "U-Net"), ("segformer", "SegFormer-B0")]:
    ks = [f"{m}_base"] + sorted(k for k in R if k.startswith(f"{m}_imp_")) + [f"{m}_base_tta", f"{m}_base_pp"]
    ks = [k for k in ks if k in R]
    if len(ks) > 2:
        y = np.arange(len(ks)); plt.figure(figsize=(6, 2.8))
        plt.barh(y - .2, [V(k) for k in ks], .4, label="validation", color="#8DA0CB")
        plt.barh(y + .2, [T(k) for k in ks], .4, label="test", color=C[m])
        plt.yticks(y, [k.replace(f"{m}_", "") for k in ks]); plt.gca().invert_yaxis(); plt.xlim(0.8, 0.92)
        plt.xlabel("mIoU"); plt.title(f"{nm}: one improvement at a time (single run each)"); plt.legend(frameon=False, loc="lower right")
        save(f"fig_improvements_{m}.png")

# 5. agent trials -----------------------------------------------------------------------------
fs = sorted(glob.glob("logs/agent_loss_*_trials.csv"))
if fs:
    fig, ax = plt.subplots(1, len(fs), figsize=(3.6 * len(fs), 2.8), squeeze=False)
    for a, f in zip(ax[0], fs):
        t = pd.read_csv(f); ok = t[t.state == "COMPLETE"]; pr = t[t.state == "PRUNED"]
        a.scatter(ok.number, ok.value, c="#4C72B0", label="completed")
        a.scatter(pr.number, [ok.value.min() - 0.01] * len(pr), marker="x", c="#C44E52", label="pruned")
        a.plot(ok.number, ok.value.cummax(), c="#4C72B0", lw=1); a.set_xlabel("trial"); a.set_ylabel("val mIoU (proxy run)")
        a.set_title(Path(f).stem.replace("agent_loss_", "").replace("_trials", "")); a.legend(frameon=False, fontsize=7)
    save("fig_agent_trials.png")

# 6. size vs accuracy ---------------------------------------------------------------------------
if Path("results/complexity.json").exists() and "unet_final_s0" in R:
    cx = json.load(open("results/complexity.json")); plt.figure(figsize=(4, 3))
    for m, nm in [("unet", "U-Net"), ("segformer", "SegFormer-B0")]:
        v = np.mean([T(f"{m}_final_s{s}") for s in range(3)])
        plt.scatter(cx[m]["params_total"] / 1e6, v, s=40 + 20 * cx[m]["GFLOPs"], c=C[m])
        plt.annotate(f"{nm}\n{cx[m]['GFLOPs']:.1f} GFLOPs", (cx[m]["params_total"] / 1e6, v), textcoords="offset points", xytext=(6, -22))
    plt.xlabel("parameters (millions)"); plt.ylabel("test mIoU (3-seed mean)"); plt.xlim(0, 18); save("fig_size_vs_accuracy.png")
print("figures written to", OUT)
