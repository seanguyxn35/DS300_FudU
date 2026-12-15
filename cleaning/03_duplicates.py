"""Bước 3: Duplicates - MD5 (trùng tuyệt đối) + pHash (gần trùng), gom nhóm và quyết định.

Quy tắc (Test được đóng băng, ưu tiên Test > Validate > Train):
  - Nhãn khác nhau trong nhóm   -> label_conflict: loại mọi bản Train/Val, Test chỉ báo cáo
  - Nhóm có ảnh Test            -> leak_test: loại mọi bản Train/Val
  - Nhóm có ảnh Val (không Test) -> giữ 1 bản Val lớn nhất; Val khác: dup_same_split, Train: leak_val
  - Chỉ có Train                -> giữ bản lớn nhất, còn lại dup_same_split
"""
import argparse
import hashlib
from multiprocessing import Pool

import imagehash
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils import CLEANING, N_WORKERS, ROOT, load_image, read_manifest, write_manifest

SPLIT_RANK = {"Test": 0, "Validate": 1, "Train": 2}


def hashes(rel):
    path = ROOT / rel
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    try:
        # pHash trên ảnh đã exif_transpose (qua load_image)
        ph = str(imagehash.phash(load_image(path, draft_size=(256, 256))))
    except Exception:  # noqa: BLE001
        ph = None
    return md5, ph


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def near_pairs(ph_int, threshold):
    """Mọi cặp (i, j, dist) có Hamming distance <= threshold."""
    pairs = []
    for i in range(len(ph_int) - 1):
        d = np.bitwise_count(ph_int[i + 1:] ^ ph_int[i])
        for k in np.nonzero(d <= threshold)[0]:
            pairs.append((i, i + 1 + k, int(d[k])))
    return pairs


def decide(g):
    """g: DataFrame của 1 nhóm trùng. Trả về Series dup_reason ('' = giữ)."""
    reason = pd.Series("", index=g.index)
    trainval = g["split"] != "Test"
    if g["label"].nunique() > 1:
        reason[trainval] = "label_conflict"
        return reason
    if (g["split"] == "Test").any():
        reason[trainval] = "leak_test"
        return reason
    pool = g[g["split"] == "Validate"] if (g["split"] == "Validate").any() else g
    keep = (pool["width"] * pool["height"]).idxmax()
    for idx, row in g.iterrows():
        if idx == keep:
            continue
        same = row["split"] == g.loc[keep, "split"]
        reason[idx] = "dup_same_split" if same else "leak_val"
    return reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=6,
                    help="pHash <= threshold: chắc chắn trùng")
    ap.add_argument("--verify-max", type=int, default=10,
                    help="threshold < pHash <= verify-max: chỉ nhận nếu CLIP cosine >= --clip-min")
    ap.add_argument("--clip-min", type=float, default=0.95)
    args = ap.parse_args()

    df = read_manifest()
    if "phash" not in df.columns:
        with Pool(N_WORKERS) as pool:
            res = list(tqdm(pool.imap(hashes, df["path"], chunksize=32),
                            total=len(df), desc="hash"))
        df["md5"] = [r[0] for r in res]
        df["phash"] = [r[1] for r in res]

    ok = df.index[df["phash"].notna() & ~df["is_corrupt"]]
    ph_int = np.array([int(h, 16) for h in df.loc[ok, "phash"]], dtype=np.uint64)
    # Cặp ở vùng xám (threshold, verify-max] được xác minh bằng embedding CLIP (bước 4)
    emb_file, emb_paths = CLEANING / "clip_emb.npy", CLEANING / "clip_paths.txt"
    if emb_file.exists():
        emb = np.load(emb_file)
        row_of = {p: k for k, p in enumerate(emb_paths.read_text(encoding="utf-8").split("\n"))}
        emb_row = np.array([row_of[p] for p in df.loc[ok, "path"]])
        cand = near_pairs(ph_int, args.verify_max)
        pairs, sims = [], {}
        for i, j, d in cand:
            sim = float(emb[emb_row[i]] @ emb[emb_row[j]])
            sims[(i, j)] = sim
            if d <= args.threshold or sim >= args.clip_min:
                pairs.append((i, j, d))
        print(f"Ứng viên pHash <= {args.verify_max}: {len(cand)} | nhận: {len(pairs)}")
    else:
        print("Chưa có clip_emb.npy -> chỉ dùng pHash <= threshold")
        pairs, sims = near_pairs(ph_int, args.threshold), {}

    uf = UnionFind(len(ok))
    for i, j, _ in pairs:
        uf.union(i, j)
    # MD5 trùng luôn được gom (kể cả khi pHash lỗi thì đã bị loại ở bước 1)
    for _, idxs in df.loc[ok].groupby("md5").groups.items():
        pos = [ok.get_loc(x) for x in idxs]
        for p in pos[1:]:
            uf.union(pos[0], p)

    roots = pd.Series([uf.find(i) for i in range(len(ok))], index=ok)
    sizes = roots.map(roots.value_counts())
    df["dup_group"] = pd.NA
    df.loc[ok[sizes.values > 1], "dup_group"] = roots[sizes > 1]
    df["dup_group_size"] = 1
    df.loc[ok, "dup_group_size"] = sizes.values
    df["dup_reason"] = ""
    for _, g in df[df["dup_group"].notna()].groupby("dup_group"):
        df.loc[g.index, "dup_reason"] = decide(g)
    # Test bị đóng băng: chỉ đánh dấu để báo cáo
    in_grp = df["dup_group"].notna() & (df["split"] == "Test")
    df["test_dup_issue"] = in_grp
    write_manifest(df)

    pair_df = pd.DataFrame(
        [(df.at[ok[i], "path"], df.at[ok[j], "path"], d, sims.get((i, j))) for i, j, d in pairs],
        columns=["path_a", "path_b", "dist", "clip_sim"])
    pair_df.to_csv(CLEANING / "dup_pairs.csv", index=False, encoding="utf-8")

    grp = df[df["dup_group"].notna()]
    print(f"Threshold pHash: {args.threshold} (+ xác minh CLIP >= {args.clip_min} tới {args.verify_max})")
    print(f"Cặp gần trùng: {len(pairs)}  | phân phối khoảng cách:")
    print(pair_df["dist"].value_counts().sort_index().to_string())
    print(f"\nNhóm trùng: {grp['dup_group'].nunique()}  | ảnh trong nhóm: {len(grp)}")
    print(f"MD5 trùng tuyệt đối (ảnh dư): {df.duplicated('md5').sum()}")
    print("\nẢnh bị loại theo lý do:")
    print(df.loc[df["dup_reason"] != "", "dup_reason"].value_counts().to_string())

    # Ma trận leakage: số nhóm cùng nhãn chứa cả 2 split
    print("\nLeakage (số nhóm cùng nhãn có mặt ở cả 2 split):")
    same_lab = grp.groupby("dup_group").filter(lambda g: g["label"].nunique() == 1)
    sets = same_lab.groupby("dup_group")["split"].agg(set)
    for a, b in [("Train", "Validate"), ("Train", "Test"), ("Validate", "Test")]:
        print(f"  {a:8s} <-> {b:8s}: {sum(a in s and b in s for s in sets)}")
    n_conf = grp.groupby("dup_group")["label"].nunique().gt(1).sum()
    print(f"Nhóm nhãn mâu thuẫn: {n_conf}")
    print(f"Ảnh Test nằm trong nhóm trùng (chỉ báo cáo): {df['test_dup_issue'].sum()}")


if __name__ == "__main__":
    main()
