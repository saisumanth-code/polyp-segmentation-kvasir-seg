"""Dataset statistics for Part A/D: split sizes, resolutions, class-pixel distribution."""
import json
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from data import make_split, DATA_DIR, load_split
sp = make_split(); out = {"seed": sp["seed"]}; fr = {}
for k in ["train", "val", "test"]:
    hw = [cv2.imread(str(DATA_DIR / "images" / n)).shape[:2] for n in sp[k]]
    _, m = load_split(k, 192); fr[k] = m.reshape(len(m), -1).mean(1)
    out[k] = dict(n_images=len(hw), min_res=[int(min(h for h, _ in hw)), int(min(w for _, w in hw))],
                  max_res=[int(max(h for h, _ in hw)), int(max(w for _, w in hw))],
                  polyp_pixel_pct=float(100 * m.mean()), background_pixel_pct=float(100 * (1 - m.mean())),
                  median_polyp_area_pct_per_image=float(100 * np.median(fr[k])))
print(json.dumps(out, indent=1)); Path("results").mkdir(exist_ok=True)
Path("results/dataset_stats.json").write_text(json.dumps(out, indent=1))
plt.figure(figsize=(5, 3)); plt.hist(np.concatenate(list(fr.values())) * 100, bins=40)
plt.xlabel("polyp area (% of image)"); plt.ylabel("images"); plt.tight_layout(); plt.savefig("results/polyp_area_hist.png", dpi=150)
