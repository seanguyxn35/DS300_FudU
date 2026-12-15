"""Bước 8: Đóng gói Images_clean thành Kaggle Dataset (ảnh thu nhỏ, cạnh ngắn <= 384px).

Output: kaggle_upload/  (Train/Validate/Test/<class>/*.jpg + manifest.csv + dataset-metadata.json)
        kaggle_upload.zip (để upload qua web)
"""
import argparse
import json
import shutil
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from utils import CLEAN, N_WORKERS, ROOT, read_manifest

OUT = ROOT / "kaggle_upload"
SHORT_SIDE = 384


def shrink(rel):
    src, dst = CLEAN / rel, OUT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        scale = SHORT_SIDE / min(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        im.save(dst, "JPEG", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default="30vnfoods-clean", help="tên dataset trên Kaggle")
    ap.add_argument("--user", default="YOUR_KAGGLE_USERNAME")
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    files = sorted(p.relative_to(CLEAN).as_posix() for p in CLEAN.rglob("*.jpg"))
    with Pool(N_WORKERS) as pool:
        list(tqdm(pool.imap(shrink, files, chunksize=64), total=len(files), desc="resize"))

    df = read_manifest()
    df = df[df["keep"].astype(str) == "True"]
    df["path"] = df["path"].str.replace("^Images/", "", regex=True)
    cols = ["path", "split", "label", "width", "height", "review_flags", "test_issue"]
    df[cols].to_csv(OUT / "manifest.csv", index=False, encoding="utf-8")

    (OUT / "dataset-metadata.json").write_text(json.dumps({
        "title": "30VNFoods Clean",
        "id": f"{args.user}/{args.slug}",
        "licenses": [{"name": "other"}],
    }, indent=2), encoding="utf-8")

    zip_path = shutil.make_archive(str(ROOT / "kaggle_upload"), "zip", OUT)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2**20
    print(f"{len(files)} ảnh -> {OUT} ({size:.0f} MB)\nZip: {zip_path}")


if __name__ == "__main__":
    main()
