"""Hàm dùng chung cho mọi bước clean."""
import os

# Mỗi worker chỉ 1 luồng BLAS, tránh hết RAM khi chạy multiprocessing
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "Images"
CLEAN = ROOT / "Images_clean"
QUARANTINE = ROOT / "quarantine"
CLEANING = ROOT / "cleaning"
MANIFEST = CLEANING / "manifest.csv"
SPLITS = ["Train", "Validate", "Test"]
N_WORKERS = 4  # máy 11.7 GB RAM, ảnh lớn nhất ~10 MB JPEG

# Tránh DecompressionBombError với ảnh crawl rất lớn
Image.MAX_IMAGE_PIXELS = None


def load_image(path, draft_size=None):
    """Mở ảnh -> exif_transpose -> RGB. Mọi bước đều dùng hàm này.

    draft_size: (w, h) để JPEG decoder giảm độ phân giải khi đọc (nhanh hơn),
    ảnh trả về vẫn có cả 2 cạnh >= draft_size nếu ảnh gốc đủ lớn.
    """
    im = Image.open(path)
    if draft_size and im.format == "JPEG":
        im.draft("RGB", draft_size)
    im.seek(0)  # GIF/ảnh nhiều frame: lấy frame đầu
    im = ImageOps.exif_transpose(im)
    if im.mode == "P" and "transparency" in im.info:
        im = im.convert("RGBA")
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        return bg
    return im.convert("RGB")


def contact_sheet(paths, captions, out, cols=8, cell=200):
    """Ghép nhiều ảnh thành 1 lưới thumbnail có chú thích, để review nhanh."""
    from PIL import ImageDraw, ImageFont

    try:  # font mặc định của Pillow không có dấu tiếng Việt
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    rows = max(1, -(-len(paths) // cols))
    cap_h = 30
    sheet = Image.new("RGB", (cols * cell, rows * (cell + cap_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (p, cap) in enumerate(zip(paths, captions)):
        x, y = (k % cols) * cell, (k // cols) * (cell + cap_h)
        try:
            im = load_image(ROOT / p, draft_size=(cell, cell))
            im.thumbnail((cell, cell))
            sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        except Exception:  # noqa: BLE001
            draw.text((x + 5, y + cell // 2), "UNREADABLE", fill="red", font=font)
        for line_no, line in enumerate(str(cap).split("\n")[:2]):
            draw.text((x + 3, y + cell + 2 + line_no * 13), line[:34], fill="black", font=font)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)


def read_manifest():
    return pd.read_csv(MANIFEST, keep_default_na=False, na_values=[""], low_memory=False)


def write_manifest(df):
    df.to_csv(MANIFEST, index=False, encoding="utf-8")
