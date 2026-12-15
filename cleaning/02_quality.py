"""Bước 2: Quality - độ mờ (Laplacian trên ảnh đã chuẩn hóa 512px), độ sáng, tương phản."""
from multiprocessing import Pool

import cv2
import numpy as np
from tqdm import tqdm

from utils import N_WORKERS, ROOT, load_image, read_manifest, write_manifest

NORM_SIDE = 512  # cạnh ngắn chuẩn hóa trước khi tính Laplacian


def metrics(rel):
    try:
        im = load_image(ROOT / rel, draft_size=(NORM_SIDE, NORM_SIDE))
    except Exception:  # noqa: BLE001 - file hỏng đã được ghi ở bước 1
        return {"lap_var": None, "gray_mean": None, "gray_std": None}
    gray = np.asarray(im.convert("L"))
    h, w = gray.shape
    scale = NORM_SIDE / min(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=interp)
    return {
        "lap_var": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "gray_mean": round(float(gray.mean()), 2),
        "gray_std": round(float(gray.std()), 2),
    }


def main():
    df = read_manifest()
    todo = df.index[~df["is_corrupt"]]
    with Pool(N_WORKERS) as pool:
        res = list(tqdm(pool.imap(metrics, df.loc[todo, "path"], chunksize=32),
                        total=len(todo), desc="quality"))
    for col in res[0]:
        df[col] = None
        df.loc[todo, col] = [r[col] for r in res]
    write_manifest(df)

    q = [0, .005, .01, .02, .05, .25, .5, .75, .95, 1]
    print(df[["min_side", "aspect", "lap_var", "gray_mean", "gray_std"]]
          .astype(float).quantile(q).round(2).to_string())


if __name__ == "__main__":
    main()
