"""Metrics (dataset-level, pixel-based) + post-processing."""
import cv2, numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt as edt


def postprocess(probs, thr=0.5, min_area=0, fill_holes=False, keep_largest=False):
    """probs (N,H,W) -> bool masks. All 4 knobs are chosen by the agent (agent.py thresholds)."""
    pred = probs >= thr
    if min_area <= 0 and not fill_holes and not keep_largest:
        return pred
    out = np.zeros_like(pred)
    for i, p in enumerate(pred):
        u8 = p.astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        if n > 1:
            areas = st[1:, cv2.CC_STAT_AREA]
            keep = np.where(areas >= min_area)[0] + 1
            if len(keep) == 0 and keep_largest:   # every Kvasir-SEG image contains >=1 polyp
                keep = [int(np.argmax(areas)) + 1]
            q = np.isin(lab, keep)
        else:
            q = p
        out[i] = binary_fill_holes(q) if fill_holes else q
    return out


def _safe(num, den):
    return 1.0 if den == 0 and num == 0 else num / max(den, 1e-12)


def _boundary(m):
    return m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def boundary_scores(pred, gt, tol=2):
    """Boundary F1 (tolerance `tol` px) and HD95 (px), averaged over images."""
    f1s, hds = [], []
    for p, g in zip(pred, gt):
        bp, bg = _boundary(p), _boundary(g)
        if not bp.any() and not bg.any(): f1s.append(1.0); continue
        if not bp.any() or not bg.any(): f1s.append(0.0); continue
        dg, dp = edt(~bg), edt(~bp)
        pr, rc = (dg[bp] <= tol).mean(), (dp[bg] <= tol).mean()
        f1s.append(0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
        hds.append(np.percentile(np.concatenate([dg[bp], dp[bg]]), 95))
    return float(np.mean(f1s)), (float(np.mean(hds)) if hds else float("nan"))


def compute_metrics(pred, gt, boundary=True):
    """pred, gt: bool (N,H,W). Dataset-level TP/FP/FN accumulated over all pixels (as in the brief)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum()); tn = int((~pred & ~gt).sum())
    # class 1 = polyp (foreground), class 0 = background (roles of FP/FN swap)
    cls = {1: (tp, fp, fn), 0: (tn, fn, fp)}
    iou = {c: _safe(a, a + b + d) for c, (a, b, d) in cls.items()}
    dice = {c: _safe(2 * a, 2 * a + b + d) for c, (a, b, d) in cls.items()}
    prec = {c: _safe(a, a + b) for c, (a, b, d) in cls.items()}
    rec = {c: _safe(a, a + d) for c, (a, b, d) in cls.items()}
    r = dict(mIoU=np.mean(list(iou.values())), mDice=np.mean(list(dice.values())),
             mPrecision=np.mean(list(prec.values())), mRecall=np.mean(list(rec.values())),
             PixelAcc=(tp + tn) / (tp + fp + fn + tn),
             IoU_background=iou[0], IoU_polyp=iou[1],
             fg_IoU=iou[1], fg_F1=dice[1], fg_Precision=prec[1], fg_Recall=rec[1])
    inter = (pred & gt).sum((1, 2)); union = (pred | gt).sum((1, 2))
    r["img_mean_IoU"] = float(np.mean([_safe(a, b) for a, b in zip(inter, union)]))
    r["img_mean_Dice"] = float(np.mean([_safe(2 * a, p + g) for a, p, g in
                                        zip(inter, pred.sum((1, 2)), gt.sum((1, 2)))]))
    if boundary:
        r["BoundaryF1"], r["HD95"] = boundary_scores(pred, gt)
    r = {k: float(v) for k, v in r.items()}
    r["confusion"] = [[tn, fp], [fn, tp]]    # rows = truth (bg, polyp), cols = prediction
    return r


def best_threshold_miou(probs, gt, grid=np.linspace(0.3, 0.7, 9)):
    return max(compute_metrics(probs >= t, gt, boundary=False)["mIoU"] for t in grid)
