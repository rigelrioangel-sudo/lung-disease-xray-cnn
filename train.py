"""Fine-tune DenseNet121 with weighted cross-entropy; keep the best model by validation macro-F1."""
import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import load_config, get_loaders
from model import build_model, save_checkpoint


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, labels = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="train" if train else "val"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds.append(out.argmax(1).cpu()); labels.append(y.cpu())
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return total_loss / len(labels), (preds == labels).mean(), f1_score(labels, preds, average="macro")


def plot_history(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.epoch, hist.train_loss, "o-", label="train"); ax[0].plot(hist.epoch, hist.val_loss, "o-", label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist.epoch, hist.train_acc, "o-", label="train acc"); ax[1].plot(hist.epoch, hist.val_acc, "o-", label="val acc")
    ax[1].plot(hist.epoch, hist.val_f1, "s--", label="val macro-F1")
    ax[1].set_title("Accuracy / F1"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--subset", type=int, default=None, help="images per class (quick test)")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    epochs = args.epochs or cfg["epochs"]
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    loaders, weights = get_loaders(cfg, args.subset)
    print({k: len(v.dataset) for k, v in loaders.items()}, "class weights:", [round(w, 3) for w in weights.tolist()])

    model = build_model(len(cfg["classes"])).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    os.makedirs(os.path.dirname(cfg["checkpoint"]) or ".", exist_ok=True)
    os.makedirs(cfg["results_dir"], exist_ok=True)
    best_f1, bad_epochs, hist = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        t = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(va_f1)
        hist.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc,
                         val_f1=va_f1, lr=optimizer.param_groups[0]["lr"]))
        msg = (f"epoch {epoch:2d}/{epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
               f"val loss {va_loss:.4f} acc {va_acc:.3f} F1 {va_f1:.3f} | {time.time() - t:.0f}s")
        if va_f1 > best_f1:
            best_f1, bad_epochs = va_f1, 0
            save_checkpoint(cfg["checkpoint"], model, cfg["classes"], cfg["image_size"], epoch=epoch, val_f1=va_f1)
            msg += "  * saved"
        else:
            bad_epochs += 1
        print(msg, flush=True)
        pd.DataFrame(hist).to_csv(os.path.join(cfg["results_dir"], "train_history.csv"), index=False)
        plot_history(pd.DataFrame(hist), os.path.join(cfg["results_dir"], "training_curves.png"))
        if bad_epochs >= cfg["early_stopping_patience"]:
            print(f"early stopping (no val-F1 improvement for {bad_epochs} epochs)")
            break
    print(f"best val macro-F1: {best_f1:.4f} -> {cfg['checkpoint']}")


if __name__ == "__main__":
    main()
