r"""NHÓM TRƯỞNG chạy: dựng gói dữ liệu chung -> data/public (phát cho thành viên) + data/private (đáp án test, giữ riêng).

    ..\.venv\Scripts\python.exe build_data.py                      # dữ liệu GIẢ LẬP (dùng tạm tới khi có khảo sát)
    ..\.venv\Scripts\python.exe build_data.py --survey D:\khao_sat  # dữ liệu khảo sát thật (định dạng xem README)

Chia dữ liệu theo người dùng (seed cố định):
- 50% người dùng "train": toàn bộ đánh giá + tình huống đưa vào dữ liệu học.
- 25% "dev" và 25% "test": 1/4 trong số đó là người dùng mới (cold-start, không có lịch sử).
  Người dùng cũ: giữ lại 25% đánh giá làm đáp án, phần còn lại vào dữ liệu học.
  Tình huống (thời tiết, bữa, ngân sách, món vừa chụp -> chọn món) của nhóm dev/test chỉ dùng làm truy vấn.
Sau đó đóng gói goi_thanh_vien.zip (không có data/private). Sửa tài liệu/baseline xong thì: build_data.py --pack-only
"""
import argparse
import json
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "recommend"))
from validate_dishes import (DI_UNG, INGREDIENTS_CSV, load_dishes, load_ingredients,  # noqa: E402
                             split_multi, validate)

PUBLIC, PRIVATE = BENCH / "data" / "public", BENCH / "data" / "private"
VUNG = ["Bắc", "Trung", "Nam"]
THOI_TIET = ["nóng", "lạnh", "mưa"]
BUA = ["sáng", "trưa", "tối", "ăn vặt"]
LIKE = 4  # rating >= LIKE là "thích" -> món liên quan, gain = rating - 3


# ---------------------------------------------------------------- dữ liệu giả lập

def simulate(dishes, ingredients, n_users, seed):
    """Sinh users / ratings / scenarios giả lập có cùng định dạng với khảo sát.

    Sở thích = độ phổ biến món + gu (vị, loại món, loại đạm) + ưu tiên món quê + nhân tố ẩn
    (phần không giải thích được bằng metadata, để CF có cái để học) + nhiễu.
    """
    rng = np.random.default_rng(seed)
    labels = list(dishes.index)
    n = len(labels)

    def multi_hot(col, vocab=None):
        sets = [set(split_multi(v)) - {"không"} for v in dishes[col]]
        vocab = vocab or sorted(set().union(*sets))
        return np.array([[v in s for v in vocab] for s in sets], float)

    dam = sorted(k for k, (nhom, _) in ingredients.items() if nhom == "đạm")
    f_vi, f_dam = multi_hot("vi_chinh"), multi_hot("nguyen_lieu_chinh", dam)
    loai = sorted(dishes["loai_mon"].unique())
    f_loai = np.array([[x == lo for lo in loai] for x in dishes["loai_mon"]], float)
    region = dishes["vung_mien"].to_numpy()
    gia_min = dishes["gia_min_vnd"].astype(int).to_numpy()
    chay_no = (dishes["an_chay"] == "không").to_numpy()
    allergens = [set(split_multi(v)) - {"không"} for v in dishes["di_ung"]]
    tt_sets = [set(split_multi(v)) for v in dishes["thoi_tiet"]]
    bua_sets = [set(split_multi(v)) for v in dishes["bua_an"]]
    latent = rng.normal(0, 1, (n, 3))
    pop = rng.normal(0, 0.5, n)
    # độ giống giữa 2 món (cho tình huống có món vừa chụp): metadata + nhân tố ẩn
    meta = np.hstack([f_vi, f_dam, f_loai])
    meta = meta / np.linalg.norm(meta, axis=1, keepdims=True)
    lat = latent / np.linalg.norm(latent, axis=1, keepdims=True)
    sim = 0.6 * meta @ meta.T + 0.4 * lat @ lat.T

    users, ratings, scenarios = [], [], []
    for u in range(n_users):
        uid = f"U{u + 1:03d}"
        vung = rng.choice(VUNG, p=[0.35, 0.25, 0.40])
        an_chay = rng.random() < 0.08
        di_ung = [a for a, p in [("hải sản", .10), ("đậu phộng", .05), ("gluten", .03), ("trứng", .03),
                                 ("đậu nành", .02)] if rng.random() < p]
        budget = int(rng.choice([30000, 50000, 70000, 100000], p=[.25, .40, .25, .10]))
        users.append({"user_id": uid, "vung": vung, "an_chay": "có" if an_chay else "không",
                      "di_ung": ";".join(di_ung) or "không", "ngan_sach": budget})

        forbidden = np.array([(an_chay and chay_no[i]) or bool(set(di_ung) & allergens[i]) for i in range(n)])
        home = (region == vung) | (region == "Toàn quốc")
        util = (pop + f_vi @ rng.normal(0, .6, f_vi.shape[1]) + f_loai @ rng.normal(0, .5, len(loai))
                + f_dam @ rng.normal(0, .5, len(dam)) + 0.6 * home + latent @ rng.normal(0, .7, 3)
                + rng.normal(0, .4, n))
        z = (util - util.mean()) / util.std()
        eaten = (rng.random(n) < 1 / (1 + np.exp(-(0.4 + 1.2 * home + 0.5 * pop)))) & ~forbidden
        for i in np.flatnonzero(eaten):
            r = int(np.clip(np.rint(3.2 + 1.1 * z[i] + rng.normal(0, .5)), 1, 5))
            ratings.append({"user_id": uid, "label": labels[i], "rating": r})

        for _ in range(4):
            tt, bua = rng.choice(THOI_TIET), rng.choice(BUA, p=[.3, .3, .3, .1])
            ns = int(rng.choice([budget, budget, 30000, 50000, 70000, 100000]))
            liked = [i for i in np.argsort(-z)[:8] if not forbidden[i]]
            anchor = int(rng.choice(liked)) if liked and rng.random() < 0.5 else None
            score = util.copy()
            score += [0.9 if tt in s else (0.3 if "mọi thời tiết" in s else -0.6) for s in tt_sets]
            score += [1.0 if bua in s else -1.2 for s in bua_sets]
            if anchor is not None:
                score += 1.5 * sim[anchor]
            ok = ~forbidden & (gia_min <= ns)
            if anchor is not None:
                ok[anchor] = False
            if ok.sum() == 0:
                continue
            score = np.where(ok, score + rng.gumbel(0, .5, n), -np.inf)
            n_pick = min(int(rng.choice([1, 2, 3], p=[.2, .3, .5])), int(ok.sum()))
            scenarios.append({"user_id": uid, "thoi_tiet": tt, "bua": bua, "ngan_sach": ns,
                              "anchor_label": labels[anchor] if anchor is not None else "",
                              "chon": ";".join(labels[i] for i in np.argsort(-score)[:n_pick])})
    return pd.DataFrame(users), pd.DataFrame(ratings), pd.DataFrame(scenarios)


# ---------------------------------------------------------------- dữ liệu khảo sát

def load_survey(folder, labels):
    """Đọc 3 file khảo sát đã chuẩn hóa (định dạng trong README) và kiểm tra."""
    folder = Path(folder)
    read = lambda name: pd.read_csv(folder / name, encoding="utf-8-sig", dtype=str, keep_default_na=False)  # noqa: E731
    users, ratings, scenarios = read("users.csv"), read("ratings.csv"), read("scenarios.csv")
    errors = []
    ids = set(users["user_id"])
    if users["user_id"].duplicated().any():
        errors.append("users.csv: user_id trùng")
    for name, df in [("ratings.csv", ratings), ("scenarios.csv", scenarios)]:
        if set(df["user_id"]) - ids:
            errors.append(f"{name}: user_id không có trong users.csv: {sorted(set(df['user_id']) - ids)[:5]}")
    for col, allowed in [("vung", [*VUNG, ""]), ("an_chay", ["có", "không", ""])]:
        bad = set(users[col]) - set(allowed)
        if bad:
            errors.append(f"users.csv: {col} lạ {bad}")
    bad = {a for v in users["di_ung"] for a in split_multi(v)} - set(DI_UNG)
    if bad:
        errors.append(f"users.csv: di_ung lạ {bad}")
    if set(ratings["label"]) - set(labels):
        errors.append(f"ratings.csv: label lạ {set(ratings['label']) - set(labels)}")
    if not ratings["rating"].isin(list("12345")).all():
        errors.append("ratings.csv: rating phải là 1–5")
    if ratings.duplicated(["user_id", "label"]).any():
        errors.append("ratings.csv: 1 người chấm 1 món nhiều lần")
    for col, allowed in [("thoi_tiet", THOI_TIET), ("bua", BUA)]:
        bad = set(scenarios[col]) - set(allowed)
        if bad:
            errors.append(f"scenarios.csv: {col} lạ {bad}")
    picked = {x for v in scenarios["chon"] for x in split_multi(v)} | set(scenarios["anchor_label"]) - {""}
    if picked - set(labels):
        errors.append(f"scenarios.csv: label lạ {picked - set(labels)}")
    if errors:
        sys.exit("Dữ liệu khảo sát lỗi:\n- " + "\n- ".join(errors))
    ratings["rating"] = ratings["rating"].astype(int)
    return users, ratings, scenarios


# ---------------------------------------------------------------- chia & ghi

def allergen_set(value):
    return set(split_multi(value)) - {"không"}


def violates(dish, an_chay, di_ung, ngan_sach):
    return ((an_chay and dish["an_chay"] == "không") or bool(set(di_ung) & allergen_set(dish["di_ung"]))
            or (ngan_sach is not None and int(dish["gia_min_vnd"]) > ngan_sach))


def build_queries(users, ratings, scenarios, dishes, groups, holdout, anchor_image):
    """Trả về (ratings_train, scenarios_train, {'dev': df, 'test': df})."""
    cols = ["query_id", "group", "user_id", "thoi_tiet", "bua", "ngan_sach", "anchor_label", "anchor_image",
            "an_chay", "di_ung", "exclude", "relevant"]
    prof = users.set_index("user_id")
    train_r, train_s, queries = [], [], {"dev": [], "test": []}
    for uid, g in groups.items():
        r_u, s_u = ratings[ratings["user_id"] == uid], scenarios[scenarios["user_id"] == uid]
        p = prof.loc[uid]
        base = dict.fromkeys(cols, "") | {"user_id": uid, "an_chay": p["an_chay"], "di_ung": p["di_ung"]}
        chay, du = p["an_chay"] == "có", allergen_set(p["di_ung"])
        if g == "train":
            train_r.append(r_u)
            train_s.append(s_u)
            continue
        split, kind = g.split("_")  # dev_warm, dev_cold, test_warm, test_cold
        held = r_u if kind == "cold" else r_u[r_u.index.isin(holdout)]
        train_r.append(r_u.drop(held.index))
        rel = {lab: rt - 3 for lab, rt in zip(held["label"], held["rating"])
               if rt >= LIKE and not violates(dishes.loc[lab], chay, du, None)}
        if rel:
            queries[split].append(base | {
                "group": kind, "exclude": ";".join(sorted(set(r_u["label"]) - set(held["label"]))),
                "relevant": ";".join(f"{k}:{v}" for k, v in rel.items())})
        for s in s_u.to_dict("records"):
            ns = int(s["ngan_sach"]) if str(s["ngan_sach"]).strip() else None
            rel = [lab for lab in split_multi(s["chon"]) if not violates(dishes.loc[lab], chay, du, ns)]
            if rel:
                queries[split].append(base | {
                    "group": "scenario", "thoi_tiet": s["thoi_tiet"], "bua": s["bua"], "ngan_sach": str(ns or ""),
                    "anchor_label": s["anchor_label"], "anchor_image": anchor_image(s["anchor_label"]),
                    "exclude": s["anchor_label"], "relevant": ";".join(f"{lab}:1" for lab in rel)})
    out = {}
    for split, rows in queries.items():
        df = pd.DataFrame(rows, columns=cols)
        df["query_id"] = [f"{split}-{i + 1:04d}" for i in range(len(df))]
        out[split] = df
    return pd.concat(train_r), pd.concat(train_s), out


def build_embeddings(labels):
    """CLIP ViT-B/32 (đã tính ở bước clean) cho mọi ảnh được giữ -> float16 + index."""
    m = pd.read_csv(ROOT / "cleaning" / "manifest.csv", low_memory=False, keep_default_na=False)
    paths = (ROOT / "cleaning" / "clip_paths.txt").read_text(encoding="utf-8").splitlines()
    emb = np.load(ROOT / "cleaning" / "clip_emb.npy")
    pos = {p: i for i, p in enumerate(paths)}
    keep = m[m["keep"].astype(str) == "True"]
    idx = keep[["path", "split", "label"]].copy()
    e = emb[[pos[p] for p in idx["path"]]].astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    idx["path"] = idx["path"].str.replace("Images/", "", n=1)  # cùng dạng đường dẫn với kaggle_upload/
    train = (idx["split"] == "Train").to_numpy()
    dish = np.stack([e[train & (idx["label"] == lab).to_numpy()].mean(0) for lab in labels])
    dish /= np.linalg.norm(dish, axis=1, keepdims=True)
    return idx.reset_index(drop=True), e.astype(np.float16), dish.astype(np.float32)


def pack_for_members():
    out = BENCH / "goi_thanh_vien.zip"
    files = [BENCH / f for f in ("README.md", "HUONG_DAN_TRAIN.md", "MAU_MO_TA.md", "requirements.txt", "interface.py",
                                 "evaluate.py", "chay_phuong_phap.py")]
    # chỉ mẫu + mốc tham chiếu; bài nộp (kể cả bản tham khảo của nhóm trưởng) không được phát cho thành viên
    files += [BENCH / "submissions" / f for f in ("_template.py", "baseline_popular.py", "baseline_random.py", "m0_metadata.py")]
    files += sorted(PUBLIC.glob("*"))
    files += [ROOT / "recommend" / f for f in ("recommender.py", "validate_dishes.py", "nguyen_lieu.csv")]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--survey", help="thư mục chứa users.csv, ratings.csv, scenarios.csv (khảo sát thật)")
    ap.add_argument("--source", default="khảo sát", help="ghi vào VERSION.json khi dùng --survey")
    ap.add_argument("--n-users", type=int, default=150, help="số người dùng giả lập")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--pack-only", action="store_true", help="chỉ đóng gói lại goi_thanh_vien.zip, không dựng dữ liệu")
    args = ap.parse_args()
    if args.pack_only:
        return print(f"Đã đóng gói: {pack_for_members()}")

    dishes = load_dishes(ROOT / "recommend" / "dishes.csv")
    errs = validate(dishes)
    if errs:
        sys.exit(f"dishes.csv còn {len(errs)} lỗi, chạy recommend/validate_dishes.py trước.")
    dishes = dishes.set_index("label", drop=False).sort_index()
    labels = list(dishes.index)
    ingredients = load_ingredients()

    if args.survey:
        users, ratings, scenarios = load_survey(args.survey, labels)
        source = args.source
    else:
        users, ratings, scenarios = simulate(dishes, ingredients, args.n_users, args.seed)
        source = "GIẢ LẬP"
    users = users.astype(str)

    rng = np.random.default_rng(args.seed)
    ids = rng.permutation(users["user_id"].to_numpy())
    n = len(ids)
    n_train, n_dev = n // 2, n // 4
    groups = {}
    for split, part in [("dev", ids[n_train:n_train + n_dev]), ("test", ids[n_train + n_dev:])]:
        n_cold = max(1, len(part) // 4)
        groups |= {u: f"{split}_{'cold' if j < n_cold else 'warm'}" for j, u in enumerate(part)}
    groups |= {u: "train" for u in ids[:n_train]}
    holdout = set()
    for uid, g in ratings.groupby("user_id"):
        k = max(1, int(round(len(g) * 0.25)))
        holdout |= set(rng.choice(g.index.to_numpy(), size=min(k, len(g)), replace=False))

    image_index, image_emb, dish_emb = build_embeddings(labels)
    test_imgs = image_index[image_index["split"] == "Test"]
    by_label = {lab: g["path"].to_numpy() for lab, g in test_imgs.groupby("label")}
    anchor_image = lambda lab: str(rng.choice(by_label[lab])) if lab else ""  # noqa: E731

    ratings_train, scenarios_train, queries = build_queries(
        users, ratings, scenarios, dishes, groups, holdout, anchor_image)

    for d in (PUBLIC, PRIVATE):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    w = lambda df, path: df.to_csv(path, index=False, encoding="utf-8-sig")  # noqa: E731
    w(dishes.reset_index(drop=True), PUBLIC / "dishes.csv")
    shutil.copy(INGREDIENTS_CSV, PUBLIC / "nguyen_lieu.csv")
    (PUBLIC / "labels.txt").write_text("\n".join(labels), encoding="utf-8")
    w(users, PUBLIC / "users.csv")
    w(ratings_train, PUBLIC / "ratings_train.csv")
    w(scenarios_train, PUBLIC / "scenarios_train.csv")
    w(queries["dev"], PUBLIC / "queries_dev.csv")
    w(queries["test"], PRIVATE / "queries_test.csv")
    w(image_index, PUBLIC / "image_index.csv")
    np.save(PUBLIC / "image_emb.npy", image_emb)
    np.save(PUBLIC / "dish_emb.npy", dish_emb)

    count = lambda df: df["group"].value_counts().to_dict()  # noqa: E731
    info = {"nguon": source, "ngay_dung": date.today().isoformat(), "seed": args.seed,
            "so_nguoi_dung": n, "so_danh_gia": len(ratings), "so_danh_gia_train": len(ratings_train),
            "so_tinh_huong_train": len(scenarios_train),
            "truy_van_dev": count(queries["dev"]), "truy_van_test": count(queries["test"]),
            "so_anh_embedding": len(image_index)}
    (PUBLIC / "VERSION.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    z = pack_for_members()
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print(f"\nĐã ghi {PUBLIC}\n      {PRIVATE}  (đáp án test, KHÔNG phát cho thành viên)\nGói phát cho thành viên: {z}")


if __name__ == "__main__":
    main()
