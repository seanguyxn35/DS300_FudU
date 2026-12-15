"""Bước 0: Inventory -> manifest.csv (1 dòng / ảnh)."""
import pandas as pd

from utils import IMAGES, ROOT, SPLITS, write_manifest


def main():
    rows = []
    for split in SPLITS:
        for cls_dir in sorted((IMAGES / split).iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.iterdir()):
                if f.is_file():
                    rows.append({
                        "path": f.relative_to(ROOT).as_posix(),
                        "split": split,
                        "label": cls_dir.name,
                        "filename": f.name,
                        "size_bytes": f.stat().st_size,
                    })
    df = pd.DataFrame(rows)
    write_manifest(df)

    print(f"Tổng số ảnh: {len(df)}")
    print(df.pivot_table(index="label", columns="split", values="path",
                         aggfunc="count")[SPLITS].to_string())


if __name__ == "__main__":
    main()
