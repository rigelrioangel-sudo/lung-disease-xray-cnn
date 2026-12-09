"""Dataset, stratified 70/15/15 split, augmentation and class weights."""
import os
import argparse
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def build_splits(cfg, force=False):
    """Scan <data_dir>/<class>/images/*.png and make a stratified train/val/test split.

    Paths are stored relative to data_dir so the same splits.csv works locally and on Kaggle.
    """
    path = cfg["splits_file"]
    if os.path.exists(path) and not force:
        return pd.read_csv(path)

    rows = []
    for label, cls in enumerate(cfg["classes"]):
        img_dir = os.path.join(cfg["data_dir"], cls, "images")
        for fn in sorted(os.listdir(img_dir)):
            if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                rows.append({"path": f"{cls}/images/{fn}", "label": label})
    df = pd.DataFrame(rows)

    s = cfg["split"]
    train, rest = train_test_split(df, train_size=s["train"], stratify=df["label"], random_state=cfg["seed"])
    val_frac = s["val"] / (s["val"] + s["test"])
    val, test = train_test_split(rest, train_size=val_frac, stratify=rest["label"], random_state=cfg["seed"])
    df = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    df = df.sort_values(["split", "label", "path"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    return df


def take_subset(df, n_per_class, seed=42):
    """Small stratified subset for quick tests: n per class in train, n//3 (>=5) per class in val/test."""
    parts = []
    for split, n in [("train", n_per_class), ("val", max(5, n_per_class // 3)), ("test", max(5, n_per_class // 3))]:
        d = df[df.split == split]
        parts.append(d.groupby("label").sample(n=min(n, d["label"].value_counts().min()), random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


def get_transforms(image_size, train):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            # no horizontal flip: heart position (left side) is anatomically meaningful
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ChestXrayDataset(Dataset):
    def __init__(self, df, data_dir, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.data_dir, self.paths[i])).convert("RGB")  # grayscale -> 3 ch
        return self.transform(img), self.labels[i]


def class_weights(df, num_classes):
    """Inverse-frequency weights from the TRAIN split: N / (K * count_k)."""
    counts = np.bincount(df[df.split == "train"]["label"], minlength=num_classes)
    return torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)


def get_loaders(cfg, subset=None):
    df = build_splits(cfg)
    if subset:
        df = take_subset(df, subset, cfg["seed"])
    size, bs, nw = cfg["image_size"], cfg["batch_size"], cfg["num_workers"]
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = ChestXrayDataset(df[df.split == split], cfg["data_dir"], get_transforms(size, split == "train"))
        loaders[split] = DataLoader(ds, batch_size=bs, shuffle=(split == "train"), num_workers=nw,
                                    pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    return loaders, class_weights(df, len(cfg["classes"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the split and print statistics")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild splits.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = build_splits(cfg, force=args.force)
    table = pd.crosstab(df["label"].map(dict(enumerate(cfg["classes"]))), df["split"], margins=True)
    print(table[["train", "val", "test", "All"]])
    print("class weights:", [round(w, 3) for w in class_weights(df, len(cfg["classes"])).tolist()])
