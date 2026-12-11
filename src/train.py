"""Train one model with one loss. Outputs runs/<tag>/{config.json,log.csv,best.pt,*_probs.npy}.
Model selection uses the VALIDATION set only. Test probabilities are only saved, never used here."""
import argparse, json, math, os, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from data import load_split, SegDS
from infer import predict_probs
from losses import Composite, parse_loss
from metrics import compute_metrics
from models import build_model, count_params, DEVICE


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unet", choices=["unet", "segformer"])
    p.add_argument("--encoder", default="resnet18")            # U-Net encoder (resnet18 / resnet34)
    p.add_argument("--attn", default="none")                   # 'scse' = attention in decoder (B-2)
    p.add_argument("--pretrained", type=int, default=1)
    p.add_argument("--loss", default="bce=1,dice=1")           # 'dice' or 'bce=1,dice=1,boundary=0.5'
    p.add_argument("--ramp_boundary", type=int, default=1)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--enc_lr_mult", type=float, default=1.0)   # B-2: <1 = lower LR for pretrained encoder
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--sched", default="cosine", choices=["cosine", "const"])
    p.add_argument("--aug", default="basic", choices=["none", "basic", "strong"])
    p.add_argument("--clahe", type=int, default=0)
    p.add_argument("--size", type=int, default=192)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--max_train", type=int, default=0)         # subset (used by agent proxy runs)
    p.add_argument("--tag", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--save_outputs", type=int, default=1)
    return p


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train(a, callback=None):
    set_seed(a.seed)
    torch.set_num_threads(a.threads or os.cpu_count())
    tag = a.tag or f"{a.model}_{a.loss.replace('=', '').replace(',', '-')}_s{a.seed}"
    run = Path(a.out) / tag
    if a.save_outputs: run.mkdir(parents=True, exist_ok=True)

    xtr, ytr = load_split("train", a.size, bool(a.clahe))
    xva, yva = load_split("val", a.size, bool(a.clahe))
    if a.max_train:
        sel = np.random.RandomState(0).permutation(len(xtr))[:a.max_train]; xtr, ytr = xtr[sel], ytr[sel]

    crit = Composite(parse_loss(a.loss), bool(a.ramp_boundary))
    dl = DataLoader(SegDS(xtr, ytr, a.aug, crit.needs_dist), batch_size=a.bs, shuffle=True, drop_last=True,
                    num_workers=a.workers, persistent_workers=False, generator=torch.Generator().manual_seed(a.seed))

    model = build_model(a.model, a.encoder, bool(a.pretrained), a.attn).to(DEVICE)
    total, trainable = count_params(model)
    groups = [{"params": model.encoder_params(), "lr": a.lr * a.enc_lr_mult},
              {"params": model.decoder_params(), "lr": a.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    spe = len(dl); total_steps = a.epochs * spe; warm = a.warmup * spe

    def factor(step):                       # linear warm-up, then cosine decay to 1% of the base LR
        if step < warm: return (step + 1) / warm
        if a.sched == "const": return 1.0
        pr = (step - warm) / max(1, total_steps - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * pr))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)

    log, best, best_ep, step = [], -1, -1, 0
    for ep in range(a.epochs):
        model.train(); crit.set_progress(ep / max(1, a.epochs - 1)); t0 = time.time(); tl = 0.0
        for x, y, d in dl:
            x, y, d = x.to(DEVICE), y.to(DEVICE), d.to(DEVICE)
            loss = crit(model(x), y, d)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        t_epoch = time.time() - t0
        vp = predict_probs(model, xva, DEVICE)
        m = compute_metrics(vp >= 0.5, yva, boundary=False)         # selection metric: val mIoU @0.5
        log.append(dict(epoch=ep, train_loss=tl / spe, val_mIoU=m["mIoU"], val_fgDice=m["fg_F1"], epoch_time=t_epoch))
        print(f"[{tag}] ep {ep+1}/{a.epochs} loss {tl/spe:.4f} val mIoU {m['mIoU']:.4f} "
              f"fgDice {m['fg_F1']:.4f} ({t_epoch:.0f}s)", flush=True)
        if m["mIoU"] > best:
            best, best_ep = m["mIoU"], ep
            if a.save_outputs: torch.save(model.state_dict(), run / "best.pt")
            else: best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if callback: callback(ep, m["mIoU"])

    model.load_state_dict(torch.load(run / "best.pt") if a.save_outputs else best_state)
    res = dict(tag=tag, best_epoch=best_ep, best_val_mIoU=best, params_total=total, params_trainable=trainable,
               train_time_per_epoch=float(np.mean([l["epoch_time"] for l in log])))
    res["val_probs"] = predict_probs(model, xva, DEVICE)
    res["val_masks"] = yva
    if a.save_outputs:
        xte, _ = load_split("test", a.size, bool(a.clahe))
        np.save(run / "val_probs.npy", res["val_probs"].astype(np.float16))
        np.save(run / "test_probs.npy", predict_probs(model, xte, DEVICE).astype(np.float16))
        np.save(run / "val_probs_tta.npy", predict_probs(model, xva, DEVICE, tta=True).astype(np.float16))
        np.save(run / "test_probs_tta.npy", predict_probs(model, xte, DEVICE, tta=True).astype(np.float16))
        pd.DataFrame(log).to_csv(run / "log.csv", index=False)
        (run / "config.json").write_text(json.dumps({**vars(a), **{k: v for k, v in res.items()
                                                    if not k.endswith(("probs", "masks"))}}, indent=1))
    return res


if __name__ == "__main__":
    train(get_parser().parse_args())
