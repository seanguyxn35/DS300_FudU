"""Bước 6: Kiểm tra kết quả trên Images_clean/ (đọc lại từ file, không tin manifest)."""
import importlib
import io
from multiprocessing import Pool

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from utils import CLEAN, CLEANING, IMAGES, N_WORKERS, ROOT, load_image, read_manifest

dups = importlib.import_module("03_duplicates")
quality = importlib.import_module("02_quality")


def inspect(rel):
    path = CLEAN / rel
    try:
        with Image.open(path) as im:
            fmt, mode = im.format, im.mode
            im.load()
        ph = int(str(imagehash.phash(load_image(path, draft_size=(256, 256)))), 16)
        return rel, fmt, mode, ph, ""
    except Exception as e:  # noqa: BLE001
        return rel, None, None, None, str(e)[:80]


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def unit_checks():
    src = ROOT / read_manifest().query("real_format == 'JPEG'").iloc[0]["path"]
    base = load_image(src)
    # Bản xoay sẵn 90 độ vs bản gốc + cờ EXIF Orientation=6 -> phải cùng pHash
    rotated = base.rotate(-90, expand=True)
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    base.save(buf, "JPEG", quality=95, exif=exif)
    buf.seek(0)
    d = imagehash.phash(load_image(buf)) - imagehash.phash(rotated)
    check("load_image áp exif_transpose (pHash bản EXIF vs bản xoay sẵn)", d <= 2, f"dist={d}")

    # Độ mờ không phụ thuộc độ phân giải: ảnh lớn vs bản thu nhỏ
    big = base.resize((base.width * 4, base.height * 4), Image.LANCZOS)
    vals = []
    for im in (big, base):
        p = CLEANING / "_tmp_blur.jpg"
        im.save(p, quality=95)
        vals.append(quality.metrics(p.relative_to(ROOT).as_posix())["lap_var"])
        p.unlink()
    ratio = max(vals) / max(min(vals), 1e-9)
    check("Laplacian chuẩn hóa 512px (ảnh x4 vs gốc)", ratio < 1.5,
          f"{vals[0]:.0f} vs {vals[1]:.0f}, tỉ lệ {ratio:.2f}")


def main():
    df = read_manifest()
    kept = df[df["keep"].astype(str) == "True"]
    files = sorted(p.relative_to(CLEAN).as_posix() for p in CLEAN.rglob("*") if p.is_file())
    check("Số file Images_clean = số ảnh keep trong manifest", len(files) == len(kept),
          f"{len(files)} vs {len(kept)}")
    check("Manifest đủ 25,136 dòng, mọi ảnh có quyết định", len(df) == 25136 and df["keep"].notna().all())

    orig_test = sorted(p.relative_to(IMAGES).as_posix() for p in (IMAGES / "Test").rglob("*") if p.is_file())
    clean_test = [f for f in files if f.startswith("Test/")]
    check("Test khớp 100% tên file với bản gốc", clean_test == orig_test,
          f"{len(clean_test)} vs {len(orig_test)}")

    with Pool(N_WORKERS) as pool:
        res = list(tqdm(pool.imap(inspect, files, chunksize=64), total=len(files), desc="verify"))
    bad = [r for r in res if r[4]]
    non_std = [r for r in res if not r[4] and (r[1] != "JPEG" or r[2] != "RGB")]
    check("0 file hỏng", not bad, str(bad[:3]))
    check("100% JPEG RGB", not non_std, str(non_std[:3]))

    # Chạy lại logic tìm trùng (pHash <= 6, hoặc <= 10 + CLIP >= 0.95)
    ph = np.array([r[3] for r in res], dtype=np.uint64)
    split = np.array([f.split("/")[0] for f in files])
    label = np.array([f.split("/")[1] for f in files])
    emb = np.load(CLEANING / "clip_emb.npy")
    row_of = {p: k for k, p in enumerate((CLEANING / "clip_paths.txt").read_text(encoding="utf-8").split("\n"))}
    erow = np.array([row_of["Images/" + f] for f in files])
    pairs = [(i, j) for i, j, d in dups.near_pairs(ph, 10)
             if d <= 6 or emb[erow[i]] @ emb[erow[j]] >= 0.95]
    cross = [(files[i], files[j]) for i, j in pairs if split[i] != split[j]]
    conflict_tv = [(files[i], files[j]) for i, j in pairs
                   if label[i] != label[j] and "Test" not in (split[i], split[j])]
    within_test = [(i, j) for i, j in pairs if split[i] == split[j] == "Test"]
    check("0 ảnh trùng giữa các split", not cross, str(cross[:3]))
    check("0 nhóm trùng khác nhãn trong Train/Val", not conflict_tv, str(conflict_tv[:3]))
    print(f"(info) cặp trùng còn lại trong Test - đóng băng, chỉ báo cáo: {len(within_test)}")
    print(f"(info) cặp trùng còn lại khác: {len(pairs) - len(within_test)}")

    unit_checks()


if __name__ == "__main__":
    main()
