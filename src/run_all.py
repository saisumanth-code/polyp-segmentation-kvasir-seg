"""ONE-COMMAND rerun of everything that changed (agent_loss -> composite -> final -> tables).
Works on Colab, Kaggle, or a local GPU:   python src/run_all.py
Resumable: finished runs are skipped. After each stage a zip is written to ../out_<stage>.zip."""
import glob, os, subprocess, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path("/content/ml_project")
os.chdir(HERE)
PY = sys.executable
run = lambda *c: subprocess.run([PY, *map(str, c)], check=True)

# 0. sanity checks -------------------------------------------------------
import importlib.util
if importlib.util.find_spec("segmentation_models_pytorch") is None:
    subprocess.run([PY, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "transformers",
                    "optuna", "scikit-image", "tabulate"], check=True)
import torch
print("GPU available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("STOP: no GPU. Turn on a GPU runtime first (otherwise this takes ~40 hours).")
assert (HERE / "data/Kvasir-SEG/images").exists(), "dataset folder missing"

# 1. remove ONLY the stale outputs of the stages being rerun -----------------
if not Path(".stale_cleaned").exists():
    for pat in ["results/*_comp_*.json", "results/*_final_*", "results/ensemble_*", "results/summary.md",
                "logs/agent_loss_*", "logs/agent_thr_*final*", "logs/agent_thr_ens*"]:
        for f in glob.glob(pat): os.remove(f)
    Path(".stale_cleaned").write_text("done")      # so a restart does not delete fresh results again


def pack(stage):
    out = HERE.parent / f"out_{stage}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ["results", "logs"]:
            for f in Path(d).rglob("*"):
                if f.is_file(): z.write(f)
    print("wrote", out)


for stage in ["prep", "agent_loss", "composite", "final", "tables"]:
    print(f"\n===== STAGE {stage} =====", flush=True)
    run(str(HERE / "src" / "run_experiments.py"), stage)
    pack(stage)
    if stage == "agent_loss":
        for m in ["unet", "segformer"]:
            print(open(f"logs/agent_loss_{m}.json").read())
print("\nALL DONE. Download", HERE.parent / "out_tables.zip")
