"""Grad-CAM (Selvaraju et al. 2017) for the DenseNet121 classifier, via the pytorch-grad-cam library."""
import numpy as np
import cv2
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from dataset import get_transforms


class Explainer:
    """Runs the classifier and Grad-CAM on one image."""

    def __init__(self, model, classes, image_size=224, device="cpu"):
        self.model, self.classes, self.device = model.eval(), classes, device
        self.transform = get_transforms(image_size, train=False)
        # last feature block of DenseNet (norm5), the usual Grad-CAM layer
        self.cam = GradCAM(model=self.model, target_layers=[self.model.features[-1]])

    def __call__(self, gray, class_idx=None):
        """gray: HxW uint8. Returns (probs [C], class_idx, cam HxW float in 0-1 at the input resolution)."""
        x = self.transform(Image.fromarray(gray).convert("RGB"))[None].to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), 1)[0].cpu().numpy()
        if class_idx is None:
            class_idx = int(probs.argmax())
        cam = self.cam(input_tensor=x, targets=[ClassifierOutputTarget(class_idx)])[0]   # 224x224, 0-1
        cam = cv2.resize(cam, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        return probs, class_idx, cam
