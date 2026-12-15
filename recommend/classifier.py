"""Nạp checkpoint từ train/train_local.py và nhận diện món từ 1 ảnh."""
import sys
from pathlib import Path

import timm
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cleaning"))
from utils import load_image  # noqa: E402  (exif_transpose + RGB, giống lúc clean)


class DishClassifier:
    def __init__(self, ckpt_path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.classes = ck["classes"]
        self.model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(self.classes))
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        img = ck["img"]
        # Phải khớp eval transform trong train/train_local.py
        self.tf = transforms.Compose([
            transforms.Resize(int(img * 1.14)),
            transforms.CenterCrop(img),
            transforms.ToTensor(),
            transforms.Normalize(ck["mean"], ck["std"]),
        ])

    @torch.no_grad()
    def predict(self, image_path, topk=3):
        """Trả về [(label, xác suất), ...] sắp giảm dần."""
        x = self.tf(load_image(image_path)).unsqueeze(0).to(self.device)
        probs = self.model(x).float().softmax(1)[0].cpu()
        p, i = probs.topk(topk)
        return [(self.classes[k], float(v)) for v, k in zip(p, i)]
