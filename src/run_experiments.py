"""Orchestrates every experiment of the project. Resumable: a finished run (test_probs.npy exists) is skipped.
  python run_experiments.py prep | baseline | models | losses | agent_loss | composite | improve | final | tables
Run from the PROJECT ROOT.  Common flags: --epochs N (ablation runs)  --final_epochs N  --size S  --encoder resnet18|resnet34  --pretrained 0|1
"""
import argparse, json, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("stage")
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--final_epochs", type=int, default=30)
ap.add_argument("--size", type=int, default=192); ap.add_argument("--encoder", default="resnet18")
ap.add_argument("--pretrained", type=int, default=1); ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--n_trials", type=int, default=30); ap.add_argument("--patience", type=int, default=15); ap.add_argument("--models", nargs="+", default=["unet", "segformer"])
A = ap.parse_args()
PY = sys.executable
SRC = Path(__file__).resolve().parent
def run(*c):                                   # every command starts with a script name that lives in src/
    c = [str(x) for x in c]; c[0] = str(SRC / c[0]) if not Path(c[0]).is_absolute() else c[0]
    subprocess.run([PY, *c], check=True)
common = ["--size", A.size, "--encoder", A.encoder, "--pretrained", A.pretrained, "--workers", A.workers]


def train(tag, model, epochs, extra=(), seed=0):
    if (Path("runs") / tag / "test_probs.npy").exists(): print("skip", tag); return
    run("train.py", "--model", model, "--tag", tag, "--epochs", epochs, "--seed", seed, *common, *extra)


def evaluate(name, runs, extra=()):
    run("evaluate.py", "--name", name, "--runs", *runs, *extra)


def agent_w(model):
    return json.loads(Path(f"logs/agent_loss_{model}.json").read_text())["loss_string"]


BASE = "bce=1,dice=1"        # plain baseline loss used for the model / improvement ablations
if A.stage == "prep":
    run("stats.py"); run("profile_models.py", "--size", A.size, "--encoder", A.encoder)
elif A.stage == "baseline":
    run("baseline_traditional.py", "--size", A.size)
    for n in ["trad_otsu", "trad_kmeans", "trad_rf"]: evaluate(n, [f"runs/{n}"])
    run("agent.py", "thresholds", "--runs", "runs/trad_rf", "--out", "runs/trad_rf/pp.json")
    evaluate("trad_rf_agentpp", ["runs/trad_rf"], ["--pp", "runs/trad_rf/pp.json", "--group", "trad_rf_agentpp"])
elif A.stage == "models":                      # Part D ablation 1: different models (same loss, same budget)
    for m in A.models: train(f"{m}_base", m, A.epochs, ["--loss", BASE]); evaluate(f"{m}_base", [f"runs/{m}_base"], ["--figs", 0])
elif A.stage == "losses":                      # Part C: individual losses, identical settings
    for m in A.models:
        for l in ["bce", "dice", "focal", "tversky", "focal_tversky", "lovasz", "boundary"]:
            train(f"{m}_loss_{l}", m, A.epochs, ["--loss", l]); evaluate(f"{m}_loss_{l}", [f"runs/{m}_loss_{l}"])
elif A.stage == "agent_loss":                  # Part C: agent 1 (composite weights)
    for m in A.models:
        run("agent.py", "loss", "--model", m, "--encoder", A.encoder, "--pretrained", A.pretrained, "--size", A.size,
            "--n_trials", A.n_trials, "--patience", A.patience, "--workers", A.workers)
elif A.stage == "composite":                   # manual vs agent-selected weights
    for m in A.models:
        train(f"{m}_comp_agent", m, A.epochs, ["--loss", agent_w(m)]); evaluate(f"{m}_comp_agent", [f"runs/{m}_comp_agent"])
        train(f"{m}_comp_manual", m, A.epochs, ["--loss", "bce=1,dice=1,boundary=1"]); evaluate(f"{m}_comp_manual", [f"runs/{m}_comp_manual"])
elif A.stage == "improve":                     # B-2: one at a time (on BASE) and cumulative
    steps = [("aug", ["--aug", "strong"]), ("clahe", ["--clahe", 1]), ("enclr", ["--enc_lr_mult", 0.1])]
    for m in A.models:
        if m == "unet": steps_m = steps + [("scse", ["--attn", "scse"])]
        else: steps_m = steps
        for n, fl in steps_m:                  # individual
            train(f"{m}_imp_{n}", m, A.epochs, ["--loss", BASE, *fl]); evaluate(f"{m}_imp_{n}", [f"runs/{m}_imp_{n}"])
        cum, names = [], []
        for n, fl in steps_m:                  # cumulative
            cum += fl; names.append(n); tag = f"{m}_cum_" + "+".join(names)
            train(tag, m, A.epochs, ["--loss", BASE, *cum]); evaluate(tag, [f"runs/{tag}"])
        # inference-side improvements on the base run: TTA, agent post-processing
        run("agent.py", "thresholds", "--runs", f"runs/{m}_base", "--out", f"runs/{m}_base/pp.json")
        evaluate(f"{m}_base_pp", [f"runs/{m}_base"], ["--pp", f"runs/{m}_base/pp.json", "--group", f"{m}_base_pp"])
        evaluate(f"{m}_base_tta", [f"runs/{m}_base"], ["--tta", 1, "--group", f"{m}_base_tta"])
elif A.stage == "final":                       # final config (edit final_config.json after reading the ablations)
    cfg = json.loads(Path("configs/final_config.json").read_text()) if Path("configs/final_config.json").exists() else {}
    for m in A.models:
        extra = cfg.get(m, {}).get("flags", [])   # ablations showed training-side tweaks did not help
        loss = cfg.get(m, {}).get("loss") or agent_w(m)
        for s in A.seeds:
            tag = f"{m}_final_s{s}"
            train(tag, m, A.final_epochs, ["--loss", loss, *extra], seed=s)
            run("agent.py", "thresholds", "--runs", f"runs/{tag}", "--tta", 1, "--out", f"runs/{tag}/pp.json")
            evaluate(tag, [f"runs/{tag}"], ["--pp", f"runs/{tag}/pp.json", "--tta", 1, "--figs", int(s == 0)])
    if len(A.models) == 2:
        for s in A.seeds:
            rs = [f"runs/{m}_final_s{s}" for m in A.models]
            run("agent.py", "thresholds", "--runs", *rs, "--tta", 1, "--out", f"runs/ens_final_s{s}.json")
            evaluate(f"ensemble_final_s{s}", rs, ["--pp", f"runs/ens_final_s{s}.json", "--tta", 1, "--figs", int(s == 0)])
elif A.stage == "tables":
    run("aggregate.py")
