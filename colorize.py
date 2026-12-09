"""Lung segmentation (TorchXRayVision PSPNet) + red/yellow/green colouring of Grad-CAM."""
import sys
import numpy as np
import cv2
import torch
from scipy import ndimage

# torchxrayvision inserts its internal folders into sys.path and imports a package named `model`
# (jfhealthcare baseline), which would shadow this project's model.py. Import it, then undo that.
_ours = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "model" or k.startswith("model.")}
import torchxrayvision as xrv  # noqa: E402
sys.path[:] = [p for p in sys.path if "torchxrayvision" not in p]
for _k in [k for k in sys.modules if k == "model" or k.startswith("model.")]:
    del sys.modules[_k]
sys.modules.update(_ours)

RED = (220, 40, 40)
YELLOW = (240, 200, 30)
GREEN = (40, 180, 70)


class LungSegmenter:
    """Wraps xrv.baseline_models.chestx_det.PSPNet and returns a binary Left+Right lung mask."""

    def __init__(self, threshold=0.5, device="cpu"):
        self.device = device
        self.threshold = threshold
        self.model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        self.idx = [self.model.targets.index("Left Lung"), self.model.targets.index("Right Lung")]

    @torch.no_grad()
    def __call__(self, gray):
        """gray: HxW uint8 (0-255). Returns HxW bool mask at the same resolution."""
        h, w = gray.shape
        x = xrv.datasets.normalize(gray.astype(np.float32), 255)        # -> [-1024, 1024]
        x = torch.from_numpy(x)[None, None].to(self.device)              # [1,1,H,W]; model resizes to 512
        logits = self.model(x)[0, self.idx]                              # [2,512,512]
        prob = torch.sigmoid(logits).max(0).values.cpu().numpy()         # union of both lungs
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return clean_mask(prob >= self.threshold)


def clean_mask(mask):
    """Keep the two largest connected components (the lungs) and fill holes."""
    lab, n = ndimage.label(mask)
    if n > 2:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = np.argsort(sizes)[-2:] + 1
        mask = np.isin(lab, keep)
    return ndimage.binary_fill_holes(mask)


def color_regions(cam, lung_mask, is_normal, red_t=0.6, yellow_t=0.3):
    """Return an HxWx3 uint8 colour layer (zeros outside lungs) and per-colour lung-area fractions.

    Order: mask FIRST, then normalize CAM to 0-1 using only in-lung values, then threshold.
    """
    layer = np.zeros(lung_mask.shape + (3,), np.uint8)
    if lung_mask.sum() == 0:
        return layer, {"red": 0.0, "yellow": 0.0, "green": 0.0}
    if is_normal:
        layer[lung_mask] = GREEN
        return layer, {"red": 0.0, "yellow": 0.0, "green": 1.0}

    vals = cam[lung_mask]
    lo, hi = vals.min(), vals.max()
    norm = np.zeros_like(cam, dtype=np.float32)
    norm[lung_mask] = (vals - lo) / (hi - lo) if hi > lo else 0.0

    red = lung_mask & (norm >= red_t)
    yellow = lung_mask & (norm >= yellow_t) & ~red
    green = lung_mask & ~red & ~yellow
    layer[red], layer[yellow], layer[green] = RED, YELLOW, GREEN
    total = lung_mask.sum()
    return layer, {"red": red.sum() / total, "yellow": yellow.sum() / total, "green": green.sum() / total}


def blend(gray, layer, lung_mask, alpha=0.45):
    """Semi-transparent blend of the colour layer over the X-ray (only inside lungs)."""
    rgb = np.stack([gray] * 3, -1).astype(np.float32)
    out = rgb.copy()
    m = lung_mask
    out[m] = (1 - alpha) * rgb[m] + alpha * layer[m].astype(np.float32)
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return out


def add_legend(img, scale=2):
    """Upscale for readability and append a legend strip below the image."""
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    strip = np.full((40, w, 3), 255, np.uint8)
    items = [(RED, "Diseased"), (YELLOW, "Possibly diseased"), (GREEN, "Healthy")]
    x = 8
    for color, text in items:
        cv2.rectangle(strip, (x, 12), (x + 16, 28), color, -1)
        cv2.putText(strip, text, (x + 22, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        x += 30 + cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
    return np.vstack([img, strip])


def colorize(gray, cam, lung_mask, probs, classes, normal_class="Normal", cfg=None):
    """Colour the lungs given the classifier output. Returns (image_with_legend, info dict)."""
    cfg = cfg or {}
    p_normal = float(probs[classes.index(normal_class)])
    pred = classes[int(np.argmax(probs))]
    disease_prob = 1 - p_normal
    is_normal = pred == normal_class or disease_prob < cfg.get("disease_prob_threshold", 0.5)
    layer, frac = color_regions(cam, lung_mask, is_normal,
                                cfg.get("red_threshold", 0.6), cfg.get("yellow_threshold", 0.3))
    out = blend(gray, layer, lung_mask, cfg.get("overlay_alpha", 0.45))

    coverage = float(lung_mask.mean())
    lo, hi = cfg.get("mask_min_coverage", 0.10), cfg.get("mask_max_coverage", 0.60)
    warning = None
    if not lo <= coverage <= hi:
        warning = (f"Lung segmentation may be unreliable (lungs cover {coverage:.0%} of the image; "
                   f"expected {lo:.0%}-{hi:.0%}).")
    info = {"prediction": pred, "disease_prob": disease_prob, "all_green": is_normal,
            "fractions": frac, "lung_coverage": coverage, "warning": warning}
    return add_legend(out), info


def analyze(gray, explainer, segmenter, cfg):
    """Full pipeline on one HxW uint8 image: classify -> Grad-CAM -> lung mask -> colour.

    Returns (probs, colored_image_with_legend, info).
    """
    probs, _, cam = explainer(gray)
    mask = segmenter(gray)
    img, info = colorize(gray, cam, mask, probs, explainer.classes, cfg.get("normal_class", "Normal"), cfg)
    return probs, img, info


if __name__ == "__main__":
    # Generate example outputs: python colorize.py --per-class 2  (or --images a.png b.png)
    import os, glob, random, argparse
    from PIL import Image
    from dataset import load_config, build_splits
    from model import load_model
    from gradcam import Explainer

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--per-class", type=int, default=2, help="random TEST images per class")
    ap.add_argument("--out", default="results/samples")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model, ckpt = load_model(cfg["checkpoint"])
    explainer = Explainer(model, ckpt["classes"], ckpt["image_size"])
    segmenter = LungSegmenter(cfg.get("lung_mask_threshold", 0.5))
    if args.images:
        paths = args.images
    else:
        df = build_splits(cfg); test = df[df.split == "test"]
        random.seed(cfg["seed"])
        paths = [os.path.join(cfg["data_dir"], p) for c in range(len(ckpt["classes"]))
                 for p in random.sample(test[test.label == c].path.tolist(), args.per_class)]
    os.makedirs(args.out, exist_ok=True)
    for p in paths:
        gray = np.array(Image.open(p).convert("L"))
        probs, img, info = analyze(gray, explainer, segmenter, cfg)
        true = os.path.basename(os.path.dirname(os.path.dirname(p)))
        orig = add_legend(np.stack([gray] * 3, -1))
        orig[-40:] = 255
        panel = np.hstack([orig, np.full((orig.shape[0], 10, 3), 255, np.uint8), img])
        name = f"{true}__{os.path.splitext(os.path.basename(p))[0]}.png"
        Image.fromarray(panel).save(os.path.join(args.out, name))
        fr = info["fractions"]
        print(f"{name:45s} pred={info['prediction']:16s} P(disease)={info['disease_prob']:.2f} "
              f"red={fr['red']:.0%} yellow={fr['yellow']:.0%} green={fr['green']:.0%} "
              f"lungs={info['lung_coverage']:.0%}" + (f"  WARNING" if info["warning"] else ""))
