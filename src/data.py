"""Data utilities: fixed split, cached arrays, augmentation (hand-written, no extra deps)."""
import json, os
from pathlib import Path
import cv2, numpy as np, torch
from scipy.ndimage import distance_transform_edt as edt
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent      # project root (src/ is one level below)
DATA_DIR = Path(os.environ.get("KVASIR_DIR", ROOT / "data" / "Kvasir-SEG"))
CACHE_DIR = ROOT / "cache"
SPLIT_FILE = ROOT / "configs" / "splits.json"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet statistics (pretrained encoders)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def list_images():
    d = DATA_DIR / "images"
    if not d.exists():
        raise FileNotFoundError(f"{d} not found. Download Kvasir-SEG and unzip so that "
                                f"{DATA_DIR}/images and {DATA_DIR}/masks exist (see README).")
    return sorted(p.name for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def make_split(seed=42, ratios=(0.8, 0.1, 0.1), force=False):
    """Fixed random 80/10/10 split. Saved to splits.json and re-used by EVERY experiment."""
    if SPLIT_FILE.exists() and not force:
        return json.loads(SPLIT_FILE.read_text())
    names = list_images()
    idx = np.random.RandomState(seed).permutation(len(names))
    n = len(names); ntr, nva = int(ratios[0] * n), int(ratios[1] * n)
    pick = lambda ids: [names[i] for i in ids]
    split = {"seed": seed, "train": pick(idx[:ntr]), "val": pick(idx[ntr:ntr + nva]),
             "test": pick(idx[ntr + nva:])}
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1))
    return split


def apply_clahe(img):
    """CLAHE on the L channel of Lab (contrast normalisation for endoscopy lighting)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def load_split(split, size, clahe=False):
    """Returns imgs uint8 (N,S,S,3) RGB and masks uint8 (N,S,S) in {0,1}. Cached on disk."""
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / f"{split}_{size}_{int(clahe)}.npz"
    if f.exists():
        z = np.load(f); return z["imgs"], z["masks"]
    names = make_split()[split]
    imgs, masks = [], []
    for n in names:
        im = cv2.cvtColor(cv2.imread(str(DATA_DIR / "images" / n)), cv2.COLOR_BGR2RGB)
        mk = cv2.imread(str(DATA_DIR / "masks" / n), cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        mk = (cv2.resize(mk, (size, size), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
        imgs.append(apply_clahe(im) if clahe else im); masks.append(mk)
    imgs, masks = np.stack(imgs), np.stack(masks)
    np.savez(f, imgs=imgs, masks=masks)
    return imgs, masks


def to_tensor(imgs_uint8):
    """(N,H,W,3) uint8 -> normalised float tensor (N,3,H,W)."""
    x = (imgs_uint8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


# ----------------------------------------------------------------------------- augmentation
def augment(img, m, rng, kind):
    if kind == "none":
        return img, m
    if rng.random() < 0.5: img, m = img[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5: img, m = img[::-1], m[::-1]
    k = int(rng.integers(0, 4)); img, m = np.rot90(img, k), np.rot90(m, k)
    img, m = np.ascontiguousarray(img), np.ascontiguousarray(m)
    if kind != "strong":
        return img, m
    h, w = m.shape
    if rng.random() < 0.7:  # random affine: rotation, scale, translation
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-30, 30), rng.uniform(0.8, 1.2))
        M[:, 2] += rng.uniform(-0.1, 0.1, 2) * (w, h)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    if rng.random() < 0.7:  # colour jitter: contrast, brightness, saturation, hue
        f = img.astype(np.float32); mu = f.mean()
        f = ((f - mu) * rng.uniform(0.8, 1.2) + mu) * rng.uniform(0.8, 1.2)
        hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-3, 3)) % 180
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if rng.random() < 0.2:  # mild elastic deformation
        amp = 0.04 * w
        def field():
            d = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 8)
            return d / (np.abs(d).max() + 1e-8) * amp
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx + field(), gy + field()
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return img, m


def signed_dist(m):
    """Normalised signed distance map (negative inside the polyp, positive outside) for Boundary loss."""
    m = m.astype(bool)
    if not m.any():
        return np.zeros(m.shape, np.float32)
    d = edt(~m) - edt(m)
    return (d / (np.abs(d).max() + 1e-6)).astype(np.float32)


class SegDS(Dataset):
    def __init__(self, imgs, masks, aug="none", with_dist=False):
        self.imgs, self.masks, self.aug, self.with_dist, self._rng = imgs, masks, aug, with_dist, None

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        if self._rng is None:  # created lazily so every DataLoader worker gets its own stream
            self._rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        img, m = augment(self.imgs[i], self.masks[i], self._rng, self.aug)
        x = to_tensor(img[None])[0]
        y = torch.from_numpy(m[None].astype(np.float32))
        d = torch.from_numpy(signed_dist(m)[None]) if self.with_dist else torch.zeros_like(y)
        return x, y, d
