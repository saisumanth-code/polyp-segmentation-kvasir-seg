"""Segmentation losses. All take logits (B,1,H,W), target (B,1,H,W) in {0,1}, dist (B,1,H,W) signed distance."""
import torch, torch.nn as nn, torch.nn.functional as F


def bce_loss(z, y, d=None):
    return F.binary_cross_entropy_with_logits(z, y)                       # distribution-based


def dice_loss(z, y, d=None, smooth=1.0):                                   # region-based
    p = torch.sigmoid(z).flatten(1); y = y.flatten(1)
    return (1 - (2 * (p * y).sum(1) + smooth) / (p.sum(1) + y.sum(1) + smooth)).mean()


def focal_loss(z, y, d=None, alpha=0.75, gamma=2.0):                       # hard-pixel mining
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    pt = torch.exp(-bce)
    a = alpha * y + (1 - alpha) * (1 - y)                                  # alpha weights the rare foreground
    return (a * (1 - pt) ** gamma * bce).mean()


def tversky_loss(z, y, d=None, a=0.3, b=0.7, smooth=1.0):                  # asymmetric FP/FN penalty
    p = torch.sigmoid(z).flatten(1); y = y.flatten(1)
    tp = (p * y).sum(1); fp = (p * (1 - y)).sum(1); fn = ((1 - p) * y).sum(1)
    return (1 - (tp + smooth) / (tp + a * fp + b * fn + smooth)).mean()


def focal_tversky_loss(z, y, d=None, a=0.3, b=0.7, gamma=0.75, smooth=1.0):
    p = torch.sigmoid(z).flatten(1); y = y.flatten(1)
    tp = (p * y).sum(1); fp = (p * (1 - y)).sum(1); fn = ((1 - p) * y).sum(1)
    return ((1 - (tp + smooth) / (tp + a * fp + b * fn + smooth)).clamp(min=1e-6) ** gamma).mean()


def _lovasz_grad(gts):
    n = gts.sum(); inter = n - gts.cumsum(0); union = n + (1 - gts).cumsum(0)
    j = 1.0 - inter / union
    if len(gts) > 1: j[1:] = j[1:] - j[:-1]
    return j


def lovasz_hinge_loss(z, y, d=None):                                       # IoU surrogate (Berman et al. 2018)
    out = []
    for zi, yi in zip(z.flatten(1), y.flatten(1)):
        err = 1.0 - zi * (2 * yi - 1)
        err_s, perm = torch.sort(err, descending=True)
        out.append(torch.dot(F.relu(err_s), _lovasz_grad(yi[perm])))
    return torch.stack(out).mean()


def boundary_loss(z, y, d):                                                # distance-based (Kervadec et al. 2019)
    return (torch.sigmoid(z) * d).mean()


LOSSES = dict(bce=bce_loss, dice=dice_loss, focal=focal_loss, tversky=tversky_loss,
              focal_tversky=focal_tversky_loss, lovasz=lovasz_hinge_loss, boundary=boundary_loss)


def parse_loss(spec):
    """'dice' -> {'dice':1};  'bce=1,dice=0.5,boundary=0.3' -> weights dict."""
    if "=" not in spec:
        return {spec: 1.0}
    return {k.strip(): float(v) for k, v in (t.split("=") for t in spec.split(","))}


class Composite(nn.Module):
    """L_total = sum_k lambda_k L_k.  Boundary weight is ramped 0 -> lambda over the first half of
    training (region losses stabilise the model first; boundary loss alone is unstable)."""
    def __init__(self, weights, ramp_boundary=True):
        super().__init__()
        self.w = {k: v for k, v in weights.items() if v > 0}
        self.ramp = ramp_boundary and len(self.w) > 1
        self.progress = 1.0
        for k in self.w:
            assert k in LOSSES, f"unknown loss {k}"

    @property
    def needs_dist(self):
        return "boundary" in self.w

    def set_progress(self, p):
        self.progress = float(p)

    def forward(self, z, y, d):
        tot = 0.0
        for k, w in self.w.items():
            if k == "boundary" and self.ramp:
                w = w * min(1.0, self.progress / 0.5)
            tot = tot + w * LOSSES[k](z, y, d)
        return tot
