r"""Train model nhận diện 30 món trên máy local (RTX 2050 4 GB).

    ..\.venv\Scripts\python.exe train_local.py                        # EfficientNet-B0, 30 epoch
    ..\.venv\Scripts\python.exe train_local.py --model convnext_tiny.fb_in22k --epochs 20
    ..\.venv\Scripts\python.exe train_local.py --epochs 1 --limit 300  # smoke test
    ..\.venv\Scripts\python.exe train_local.py --resume                # chạy tiếp từ last.pt

Mặc định chọn theo benchmark trên máy: batch 32 (64 tràn VRAM), 4 worker đọc kaggle_upload/ (ảnh 384px).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Ổ C: chỉ còn ~2 GB -> cache pretrained weights sang D:
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import ctypes  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

# Chỉ import những gì worker DataLoader cần. Trên Windows mỗi worker import lại module này,
# nên timm/sklearn/pandas/matplotlib được import trong main() để worker nhẹ hơn (~700 MB -> ít hơn nhiều).
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from torchvision import datasets, transforms  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SPLITS = ["Train", "Validate", "Test"]
EVAL_WORKERS = 2  # Validate/Test ít ảnh, 2 worker là đủ và đỡ tốn RAM
MIN_FREE_RAM_GB = 3.0


def free_ram_gb():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        st = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / 2**30
    except AttributeError:  # không phải Windows
        return float("inf")


def build_transforms(img):
    train = transforms.Compose([
        transforms.RandomResizedCrop(img, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.2),
    ])
    # Giữ khớp với recommend/classifier.py (đọc img/resize từ checkpoint)
    evaluate = transforms.Compose([
        transforms.Resize(int(img * 1.14)),
        transforms.CenterCrop(img),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evaluate


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "kaggle_upload"))
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N ảnh mỗi split (smoke test)")
    ap.add_argument("--out", default=None, help="mặc định runs/<model>")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(logits), torch.cat(ys)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import timm
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    args = parse_args()
    ram = free_ram_gb()
    print(f"RAM trống: {ram:.1f} GB")
    if ram < MIN_FREE_RAM_GB:
        print(f"CẢNH BÁO: RAM trống < {MIN_FREE_RAM_GB} GB. Hãy tắt Chrome/Zalo/Spotify... "
              f"hoặc giảm --workers (hiện {args.workers}), nếu không máy sẽ swap và chạy rất chậm.")
    out = Path(args.out or ROOT / "runs" / args.model.replace("/", "_"))
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device} {torch.cuda.get_device_name(0) if device == 'cuda' else ''} | out: {out}")

    train_tf, eval_tf = build_transforms(args.img)
    ds = {s: datasets.ImageFolder(Path(args.data) / s, train_tf if s == "Train" else eval_tf) for s in SPLITS}
    classes = ds["Train"].classes
    assert all(ds[s].classes == classes for s in SPLITS), "Thứ tự lớp giữa các split không khớp"
    targets = np.array(ds["Train"].targets)
    if args.limit:
        rng = np.random.default_rng(args.seed)
        ds = {s: Subset(d, rng.choice(len(d), min(args.limit, len(d)), replace=False).tolist())
              for s, d in ds.items()}
        targets = targets[ds["Train"].indices]
    for s in SPLITS:
        print(f"{s:9s}: {len(ds[s]):6d} ảnh")

    def make_loader(split):
        nw = args.workers if split == "Train" else min(EVAL_WORKERS, args.workers)
        return DataLoader(ds[split], batch_size=args.batch, shuffle=(split == "Train"), num_workers=nw,
                          pin_memory=True, persistent_workers=nw > 0, drop_last=(split == "Train"))

    # Test loader chỉ tạo sau khi đóng worker của Train/Validate (tránh 3 nhóm worker cùng lúc)
    loaders = {s: make_loader(s) for s in ("Train", "Validate")}

    # Mất cân bằng lớp ~3.4x -> class weights trong loss
    counts = np.bincount(targets, minlength=len(classes)).clip(min=1)
    class_w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w.to(device), label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(loaders["Train"]), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    history, best_f1, start = [], -1.0, 1
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        history, best_f1, start = ck["history"], ck["best_f1"], ck["epoch"] + 1
        print(f"Resume từ epoch {ck['epoch']} (best val macro-F1 {best_f1:.4f})")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    for epoch in range(start, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loaders["Train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(y)
            n += len(y)
        logits, ys = predict(model, loaders["Validate"], device)
        pred = logits.argmax(1)
        row = {"epoch": epoch, "train_loss": total / n,
               "val_loss": nn.functional.cross_entropy(logits, ys).item(),
               "val_acc": (pred == ys).float().mean().item(),
               "val_macro_f1": f1_score(ys, pred, average="macro"),
               "lr": scheduler.get_last_lr()[0], "sec": time.time() - t0}
        history.append(row)
        is_best = row["val_macro_f1"] > best_f1
        if is_best:
            best_f1 = row["val_macro_f1"]
            torch.save({"model_name": args.model, "classes": classes, "img": args.img,
                        "mean": MEAN, "std": STD, "epoch": epoch, "val_macro_f1": best_f1,
                        "state_dict": model.state_dict()}, out / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best_f1": best_f1, "epoch": epoch}, out / "last.pt")
        pd.DataFrame(history).to_csv(out / "log.csv", index=False)
        eta = (args.epochs - epoch) * row["sec"] / 60
        print(f"epoch {epoch:2d}/{args.epochs} | train_loss {row['train_loss']:.4f} | val_loss {row['val_loss']:.4f} "
              f"| val_acc {row['val_acc']:.4f} | val_F1 {row['val_macro_f1']:.4f}{' *' if is_best else ''} "
              f"| {row['sec']:.0f}s | còn ~{eta:.0f} phút", flush=True)

    # ---- Đánh giá trên Test bằng checkpoint tốt nhất theo Validate
    loaders.clear()  # đóng worker Train/Validate trước khi mở worker Test
    best = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["state_dict"])
    logits, ys = predict(model, make_loader("Test"), device)
    probs = logits.softmax(1)
    pred = probs.argmax(1)
    metrics = {"model": args.model, "best_epoch": best["epoch"], "best_val_macro_f1": best_f1,
               "test_top1": (pred == ys).float().mean().item(),
               "test_top5": (logits.topk(5, 1).indices == ys[:, None]).any(1).float().mean().item(),
               "test_macro_f1": f1_score(ys, pred, average="macro"), "n_test": len(ys)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    present = sorted(set(ys.tolist()) | set(pred.tolist()))
    rep = classification_report(ys, pred, labels=present, target_names=[classes[i] for i in present],
                                digits=4, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / "test_report.csv")

    test_ds = ds["Test"].dataset if isinstance(ds["Test"], Subset) else ds["Test"]
    idx = ds["Test"].indices if isinstance(ds["Test"], Subset) else range(len(test_ds))
    pd.DataFrame({
        "path": [Path(test_ds.samples[i][0]).relative_to(args.data).as_posix() for i in idx],
        "label": [classes[i] for i in ys], "pred": [classes[i] for i in pred],
        "conf": probs.max(1).values.numpy().round(4),
    }).query("label != pred").sort_values("conf", ascending=False).to_csv(out / "test_errors.csv", index=False)

    cm = confusion_matrix(ys, pred, labels=range(len(classes)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(f"{args.model} | Test top-1 {metrics['test_top1']:.2%} | macro-F1 {metrics['test_macro_f1']:.4f}")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=120)

    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(h.epoch, h.train_loss, color="#2a78d6", lw=2, label="train")
    axes[0].plot(h.epoch, h.val_loss, color="#eb6834", lw=2, label="validate")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)
    axes[1].plot(h.epoch, h.val_macro_f1, color="#2a78d6", lw=2, marker="o", ms=3)
    axes[1].set_title("Validate macro-F1")
    for a in axes:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=120)
    print(f"Đã lưu kết quả vào {out}")


if __name__ == "__main__":
    main()
