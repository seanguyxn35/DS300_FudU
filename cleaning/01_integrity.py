"""Bước 1: Integrity - định dạng thật, file hỏng, kích thước, mode, EXIF."""
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from utils import N_WORKERS, ROOT, read_manifest, write_manifest

MAGIC = [
    (b"\xff\xd8", "JPEG"),
    (b"\x89PNG", "PNG"),
    (b"GIF8", "GIF"),
    (b"BM", "BMP"),
    (b"<", "HTML"),
]


def real_format(head):
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    stripped = head.lstrip()
    for magic, name in MAGIC:
        if (stripped if name == "HTML" else head).startswith(magic):
            return name
    return "EMPTY" if not head else "UNKNOWN"


def check(rel):
    path = ROOT / rel
    out = {"real_format": None, "is_corrupt": False, "error": "",
           "width": None, "height": None, "mode": "", "n_frames": 1,
           "exif_orientation": 1}
    with open(path, "rb") as fh:
        out["real_format"] = real_format(fh.read(16))
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            out["mode"] = im.mode
            out["n_frames"] = getattr(im, "n_frames", 1)
            out["exif_orientation"] = im.getexif().get(0x0112, 1) or 1
            im.load()  # bắt file bị cắt cụt
            w, h = im.size
        # Kích thước sau khi xoay theo EXIF (5-8 là xoay 90/270 độ)
        if out["exif_orientation"] in (5, 6, 7, 8):
            w, h = h, w
        out["width"], out["height"] = w, h
    except Exception as e:  # noqa: BLE001 - mọi lỗi decode đều tính là hỏng
        out["is_corrupt"] = True
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def main():
    df = read_manifest()
    with Pool(N_WORKERS) as pool:
        res = list(tqdm(pool.imap(check, df["path"], chunksize=32),
                        total=len(df), desc="integrity"))
    for col in res[0]:
        df[col] = [r[col] for r in res]
    df["min_side"] = df[["width", "height"]].min(axis=1)
    df["aspect"] = (df[["width", "height"]].max(axis=1) / df["min_side"]).round(3)
    write_manifest(df)

    print(df["real_format"].value_counts().to_string())
    print("\nmode:\n" + df["mode"].value_counts().to_string())
    print(f"\nFile hỏng: {df['is_corrupt'].sum()}")
    print(df.loc[df["is_corrupt"], ["path", "error"]].to_string())
    print(f"\nẢnh có EXIF orientation != 1: {(df['exif_orientation'] != 1).sum()}")
    print(f"Ảnh nhiều frame: {(df['n_frames'] > 1).sum()}")


if __name__ == "__main__":
    main()
