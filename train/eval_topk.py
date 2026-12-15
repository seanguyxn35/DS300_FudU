r"""Đánh giá lại checkpoint trên Test: Top-1/3/5, macro-F1, các cặp món hay nhầm,
ma trận nhầm lẫn có tên món tiếng Việt (cho báo cáo).

    ..\.venv\Scripts\python.exe eval_topk.py convnext_tiny efficientnet_b0

Ghi vào runs/<model>/: test_preds.csv, metrics_topk.json, confused_pairs.csv,
confusion_matrix_vi.png
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import datasets, transforms  # noqa: E402

DATA = ROOT / "kaggle_upload" / "Test"
sys.path.insert(0, str(ROOT / "cleaning"))


def run(model_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import timm
    from sklearn.metrics import confusion_matrix, f1_score
    import importlib
    TEN = importlib.import_module("10_report_figures").TEN

    out = ROOT / "runs" / model_dir
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    classes = ck["classes"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    img = ck["img"]
    tf = transforms.Compose([
        transforms.Resize(int(img * 1.14)), transforms.CenterCrop(img),
        transforms.ToTensor(), transforms.Normalize(ck["mean"], ck["std"]),
    ])
    ds = datasets.ImageFolder(DATA, tf)
    assert ds.classes == classes, "Thứ tự lớp không khớp checkpoint"
    loader = DataLoader(ds, batch_size=64, num_workers=2, pin_memory=True)

    logits = []
    with torch.no_grad():
        for x, _ in loader:
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits.append(model(x.to(device)).float().cpu())
    logits = torch.cat(logits)
    ys = torch.tensor(ds.targets)
    probs = logits.softmax(1)
    top5 = probs.topk(5, 1)
    pred = top5.indices[:, 0]

    def topk(k):
        return (top5.indices[:, :k] == ys[:, None]).any(1).float().mean().item()

    metrics = {"model": ck["model_name"], "n_test": len(ys),
               "top1": topk(1), "top3": topk(3), "top5": topk(5),
               "macro_f1": f1_score(ys, pred, average="macro"),
               "n_errors": int((pred != ys).sum())}
    (out / "metrics_topk.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame({
        "path": [Path(p).relative_to(DATA.parent).as_posix() for p, _ in ds.samples],
        "label": [classes[i] for i in ys],
        **{f"top{j + 1}": [classes[i] for i in top5.indices[:, j]] for j in range(5)},
        **{f"p{j + 1}": top5.values[:, j].numpy().round(4) for j in range(5)},
    }).to_csv(out / "test_preds.csv", index=False)

    cm = confusion_matrix(ys, pred, labels=range(len(classes)))
    rows = []
    for a in range(len(classes)):
        for b in range(a + 1, len(classes)):
            n = cm[a, b] + cm[b, a]
            if n:
                rows.append({"mon_a": TEN[classes[a]], "mon_b": TEN[classes[b]], "tong": int(n),
                             "a_thanh_b": int(cm[a, b]), "b_thanh_a": int(cm[b, a])})
    pairs = pd.DataFrame(rows).sort_values("tong", ascending=False)
    pairs.to_csv(out / "confused_pairs.csv", index=False, encoding="utf-8-sig")

    # Ma trận nhầm lẫn chuẩn hóa theo hàng, tên món có dấu
    names = [TEN[c] for c in classes]
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Dự đoán", fontsize=10)
    ax.set_ylabel("Nhãn thật", fontsize=10)
    for a in range(len(classes)):
        for b in range(len(classes)):
            if a != b and cmn[a, b] >= 0.03:
                ax.text(b, a, f"{cmn[a, b] * 100:.0f}", ha="center", va="center", fontsize=5.5, color="#b3261e")
    fig.colorbar(im, fraction=0.046, pad=0.02)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix_vi.png", dpi=200)
    plt.close(fig)

    print(json.dumps(metrics, ensure_ascii=False))
    print(pairs.head(10).to_string(index=False))


if __name__ == "__main__":
    for m in sys.argv[1:] or ["convnext_tiny"]:
        run(m)
