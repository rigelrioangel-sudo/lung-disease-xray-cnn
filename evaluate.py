"""Evaluate the best checkpoint on the test split -> results/ (metrics, confusion matrix, ROC curves)."""
import os
import json
import argparse
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import load_config, get_loaders
from model import load_model


@torch.no_grad()
def predict(model, loader, device):
    probs, labels = [], []
    for x, y in tqdm(loader, desc="test", leave=False):
        probs.append(torch.softmax(model(x.to(device)), 1).cpu()); labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--subset", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = cfg["results_dir"]; os.makedirs(out, exist_ok=True)

    model, ckpt = load_model(cfg["checkpoint"], device)
    classes = ckpt["classes"]
    loaders, _ = get_loaders(cfg, args.subset)
    probs, y = predict(model, loaders["test"], device)
    pred = probs.argmax(1)

    # --- metrics ---
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(classes)), zero_division=0)
    yb = label_binarize(y, classes=range(len(classes)))
    metrics = {"n_test": int(len(y)), "accuracy": accuracy_score(y, pred),
               "macro": dict(zip(["precision", "recall", "f1"],
                                 precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[:3])),
               "weighted": dict(zip(["precision", "recall", "f1"],
                                    precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)[:3])),
               "per_class": {}}

    # --- ROC (one-vs-rest) ---
    plt.figure(figsize=(6.5, 6))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(yb[:, i], probs[:, i])
        a = auc(fpr, tpr)
        metrics["per_class"][c] = {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i]), "auc": a}
        plt.plot(fpr, tpr, lw=2, label=f"{c} (AUC = {a:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves (one-vs-rest)")
    plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig(os.path.join(out, "roc_curves.png"), dpi=150); plt.close()
    metrics["macro"]["auc"] = float(np.mean([m["auc"] for m in metrics["per_class"].values()]))

    # --- confusion matrix (counts + row-normalized) ---
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax[0], cmap="Blues", colorbar=False, xticks_rotation=20)
    ax[0].set_title("Confusion matrix (counts)")
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    ConfusionMatrixDisplay(cmn, display_labels=classes).plot(ax=ax[1], cmap="Blues", colorbar=False,
                                                             xticks_rotation=20, values_format=".2f")
    ax[1].set_title("Confusion matrix (row-normalized = recall)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "confusion_matrix.png"), dpi=150); plt.close()

    # --- save ---
    report = classification_report(y, pred, labels=range(len(classes)), target_names=classes, digits=4, zero_division=0)
    with open(os.path.join(out, "classification_report.txt"), "w") as fh:
        fh.write(report + f"\nMacro AUC: {metrics['macro']['auc']:.4f}\n")
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    print(report)
    print(f"accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro']['f1']:.4f} | macro AUC {metrics['macro']['auc']:.4f}")
    print("saved to", out)


if __name__ == "__main__":
    main()
