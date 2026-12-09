"""DenseNet121 (ImageNet-pretrained, as in CheXNet) with a new classification head."""
import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes, pretrained=True):
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def save_checkpoint(path, model, classes, image_size, **extra):
    torch.save({"state_dict": model.state_dict(), "classes": classes, "image_size": image_size, **extra}, path)


def load_model(path, device="cpu"):
    """Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
