"""Optuna search AGENTS. They only ever see TRAIN and VALIDATION data (never test).

  python agent.py loss --model unet          # agent 1: composite-loss weights lambda_k
  python agent.py thresholds --runs runs/X   # agent 2: binarisation thr, min-area, fill-holes, keep-largest

Each agent: objective = maximise validation mIoU | strategy = TPE sampler (+ median pruner for agent 1)
| stopping rule = n_trials reached OR `patience` trials without improvement | every trial is logged to CSV.
"""
import argparse, json
from pathlib import Path
import numpy as np, optuna
from data import load_split
from metrics import compute_metrics, postprocess, best_threshold_miou

optuna.logging.set_verbosity(optuna.logging.WARNING)
Path("logs").mkdir(exist_ok=True)


def stop_after_patience(patience):
    def cb(study, trial):
        if trial.number - study.best_trial.number >= patience:
            print(f"[agent] stopping: no improvement for {patience} trials"); study.stop()
    return cb


# ------------------------------------------------------------------ agent 2: post-processing thresholds
def tune_postproc(val_probs, val_masks, n_trials=150, patience=40, seed=0, log_csv=None):
    H = val_probs.shape[1]
    def objective(t):
        thr = t.suggest_float("thr", 0.1, 0.9, step=0.01)
        ma = t.suggest_int("min_area", 0, int(0.05 * H * H), step=max(1, H * H // 2000))
        fh = t.suggest_categorical("fill_holes", [False, True])
        kl = t.suggest_categorical("keep_largest", [False, True])
        return compute_metrics(postprocess(val_probs, thr, ma, fh, kl), val_masks, boundary=False)["mIoU"]
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(objective, n_trials=n_trials, callbacks=[stop_after_patience(patience)])
    if log_csv: st.trials_dataframe().to_csv(log_csv, index=False)
    return st.best_params, st.best_value


# ------------------------------------------------------------------ agent 1: composite-loss weights
def tune_loss(a):
    from train import get_parser, train
    comps = a.components.split(",")
    base = get_parser().parse_args(["--model", a.model, "--encoder", a.encoder, "--pretrained", str(a.pretrained),
                                    "--size", str(a.size), "--epochs", str(a.proxy_epochs),
                                    "--max_train", str(a.proxy_train), "--save_outputs", "0",
                                    "--workers", str(a.workers), "--aug", "basic", "--seed", "0"])

    def objective(trial):
        w = {c: trial.suggest_float(f"w_{c}", 0.0, 1.0) for c in comps}
        s = sum(w.values())
        if s < 1e-3: raise optuna.TrialPruned()
        w = {c: v / s for c, v in w.items()}                   # lambdas on the simplex (sum = 1)
        base.loss = ",".join(f"{c}={v:.4f}" for c, v in w.items()); base.tag = f"agent_t{trial.number}"
        def cb(ep, score):
            trial.report(score, ep)
            if trial.should_prune(): raise optuna.TrialPruned()
        r = train(base, cb)
        score = best_threshold_miou(r["val_probs"], r["val_masks"])      # val mIoU at best thr of coarse grid
        trial.set_user_attr("normalised_weights", w)
        return score

    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=a.startup),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=a.startup, n_warmup_steps=2))
    st.optimize(objective, n_trials=a.n_trials, callbacks=[stop_after_patience(a.patience)])
    st.trials_dataframe().to_csv(f"logs/agent_loss_{a.model}_trials.csv", index=False)
    w = st.best_trial.user_attrs["normalised_weights"]
    out = dict(model=a.model, best_val_mIoU=st.best_value, weights=w,
               loss_string=",".join(f"{c}={v:.4f}" for c, v in w.items()),
               n_trials_run=len(st.trials), budget=dict(proxy_epochs=a.proxy_epochs, proxy_train=a.proxy_train,
                                                       n_trials=a.n_trials, patience=a.patience))
    Path(f"logs/agent_loss_{a.model}.json").write_text(json.dumps(out, indent=1)); print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("loss")
    l.add_argument("--model", default="unet"); l.add_argument("--encoder", default="resnet18")
    l.add_argument("--pretrained", type=int, default=1); l.add_argument("--size", type=int, default=192)
    l.add_argument("--components", default="bce,dice,lovasz,boundary,focal_tversky")
    l.add_argument("--n_trials", type=int, default=30); l.add_argument("--patience", type=int, default=15)
    l.add_argument("--startup", type=int, default=8, help="random trials before TPE starts modelling")
    l.add_argument("--proxy_epochs", type=int, default=4); l.add_argument("--proxy_train", type=int, default=400)
    l.add_argument("--workers", type=int, default=2)
    t = sub.add_parser("thresholds")
    t.add_argument("--runs", nargs="+", required=True); t.add_argument("--out", default=None)
    t.add_argument("--n_trials", type=int, default=150); t.add_argument("--patience", type=int, default=40)
    t.add_argument("--tta", type=int, default=0); t.add_argument("--size", type=int, default=192)
    a = ap.parse_args()
    if a.cmd == "loss":
        tune_loss(a)
    else:
        sfx = "_tta" if a.tta else ""
        vp = np.mean([np.load(Path(r) / f"val_probs{sfx}.npy").astype(np.float32) for r in a.runs], 0)
        _, vm = load_split("val", vp.shape[1], False)
        name = (Path(a.out).parent.name if Path(a.out).stem == "pp" else Path(a.out).stem) if a.out else Path(a.runs[0]).name
        bp, bv = tune_postproc(vp, vm, a.n_trials, a.patience, log_csv=f"logs/agent_thr_{name}.csv")
        base = compute_metrics(vp >= 0.5, vm, boundary=False)["mIoU"]
        res = dict(params=bp, val_mIoU_agent=bv, val_mIoU_default_thr0p5=base)
        Path(a.out or Path(a.runs[0]) / "pp.json").write_text(json.dumps(res, indent=1)); print(res)
