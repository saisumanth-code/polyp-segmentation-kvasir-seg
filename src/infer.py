import numpy as np, torch
from data import to_tensor


@torch.no_grad()
def predict_probs(model, imgs, device="cpu", bs=16, tta=False):
    """Sigmoid probabilities (N,H,W). tta=True averages identity + horizontal flip + vertical flip."""
    model.eval().to(device); out = []
    for i in range(0, len(imgs), bs):
        x = to_tensor(imgs[i:i + bs]).to(device)
        p = torch.sigmoid(model(x))
        if tta:
            p = p + torch.sigmoid(model(x.flip(-1))).flip(-1) + torch.sigmoid(model(x.flip(-2))).flip(-2)
            p = p / 3
        out.append(p[:, 0].cpu().numpy())
    return np.concatenate(out)
