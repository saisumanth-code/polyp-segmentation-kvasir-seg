"""B-1 table: parameters, FLOPs at the input size, inference time per image. Run this FIRST: it tells you
how fast your laptop is, so you can pick epochs/size."""
import argparse, json
from pathlib import Path
from models import build_model, count_params, count_flops, inference_time_ms, DEVICE
ap = argparse.ArgumentParser(); ap.add_argument("--size", type=int, default=192)
ap.add_argument("--encoder", default="resnet18"); ap.add_argument("--pretrained", type=int, default=0); a = ap.parse_args()
out = {}
for name, kw in [("unet", dict(encoder=a.encoder)), ("unet_scse", dict(encoder=a.encoder, attn="scse")), ("segformer", {})]:
    m = build_model(name.split("_")[0], pretrained=bool(a.pretrained), **kw)
    tot, tr = count_params(m); fl = count_flops(m, a.size)
    out[name] = dict(params_total=tot, params_trainable=tr, GFLOPs=fl / 1e9, GMACs=fl / 2e9,
                     inference_ms_cpu=inference_time_ms(m, a.size, "cpu"),
                     inference_ms_device=inference_time_ms(m, a.size, DEVICE) if DEVICE != "cpu" else None, size=a.size)
    print(name, out[name])
Path("results").mkdir(exist_ok=True); Path("results/complexity.json").write_text(json.dumps(out, indent=1))
