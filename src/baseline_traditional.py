"""Traditional (non deep-learning) baselines: Otsu, K-means, SLIC superpixels + Random Forest.
Saves val/test probability maps in runs/trad_* so evaluate.py treats them like any other model."""
import argparse, json, time
from pathlib import Path
import cv2, numpy as np
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import local_binary_pattern
from skimage.segmentation import slic
from sklearn.ensemble import RandomForestClassifier
from data import load_split


def sp_features(img, mask=None, n_segments=250):
    seg = slic(img, n_segments=n_segments, compactness=10, start_label=0, channel_axis=-1)
    n = seg.max() + 1; flat = seg.ravel(); cnt = np.maximum(np.bincount(flat, minlength=n), 1).astype(np.float32)
    lab, hsv = rgb2lab(img), rgb2hsv(img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); lbp = local_binary_pattern(gray, 8, 1, "uniform").astype(int)
    feats = []
    for ch in [lab[..., 0], lab[..., 1], lab[..., 2], hsv[..., 0], hsv[..., 1], hsv[..., 2]]:
        mu = np.bincount(flat, ch.ravel(), n) / cnt
        sd = np.sqrt(np.maximum(np.bincount(flat, (ch ** 2).ravel(), n) / cnt - mu ** 2, 0))
        feats += [mu, sd, mu - ch.mean()]                       # colour mean, std, contrast to whole image
    hist = np.bincount(flat * 10 + lbp.ravel(), minlength=n * 10).reshape(n, 10) / cnt[:, None]   # LBP texture
    H, W = gray.shape; yy, xx = np.mgrid[:H, :W]
    feats += [np.bincount(flat, yy.ravel(), n) / cnt / H, np.bincount(flat, xx.ravel(), n) / cnt / W, cnt / (H * W)]
    X = np.column_stack(feats + [hist])
    y = None if mask is None else (np.bincount(flat, mask.ravel(), n) / cnt > 0.5).astype(int)
    return seg, X, y


def otsu(img):
    a = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 1]            # a* channel: polyps are redder than mucosa
    return (cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0).astype(np.float32)


def kmeans(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(0)
    _, lbl, cen = cv2.kmeans(lab, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                             cv2.KMEANS_PP_CENTERS)
    return (lbl.reshape(img.shape[:2]) == int(np.argmax(cen[:, 1]))).astype(np.float32)


def save(name, vp, tp):
    d = Path("runs") / name; d.mkdir(parents=True, exist_ok=True)
    np.save(d / "val_probs.npy", vp.astype(np.float16)); np.save(d / "test_probs.npy", tp.astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--n_segments", type=int, default=250); a = ap.parse_args()
    xtr, ytr = load_split("train", a.size); xva, yva = load_split("val", a.size); xte, yte = load_split("test", a.size)
    for nm, f in [("trad_otsu", otsu), ("trad_kmeans", kmeans)]:
        save(nm, np.stack([f(i) for i in xva]), np.stack([f(i) for i in xte])); print("saved", nm)
    t0 = time.time(); X, Y = [], []
    for im, mk in zip(xtr, ytr):
        _, x, y = sp_features(im, mk, a.n_segments); X.append(x); Y.append(y)
    X, Y = np.vstack(X), np.concatenate(Y)
    print(f"train superpixels {X.shape}, positive rate {Y.mean():.3f}, features {time.time()-t0:.0f}s")
    rf = RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1,
                                random_state=42).fit(X, Y)
    def prob_maps(imgs):
        out = []
        for im in imgs:
            seg, x, _ = sp_features(im, None, a.n_segments); out.append(rf.predict_proba(x)[:, 1][seg])
        return np.stack(out)
    save("trad_rf", prob_maps(xva), prob_maps(xte)); print("saved trad_rf")
