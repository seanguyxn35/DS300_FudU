r"""Công cụ chung cho thành viên: thử tham số, xuất bảng điểm 30 cột và chấm chỉ số cho 1 file model.

    # 1) bảng thử tham số (mỗi --grid là 1 tham số của Model.__init__; nhiều --grid thì thử mọi tổ hợp)
    ..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py --grid k=3,5,10,20
    ..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m4.py --grid f=5,10,20 --grid lam=2,5,10
    # 2) bản chính thức (dùng tham số mặc định trong __init__): xuất outputs\<file>_scores.csv + chỉ số
    ..\.venv\Scripts\python.exe chay_phuong_phap.py submissions\tri_m3.py

Kết quả:
  results\<file>\tuning_dev.csv     (khi có --grid)
  results\<file>\metrics_dev.csv    chỉ số: NDCG@5, P@5, Hit@5 chung và theo từng nhóm truy vấn
  outputs\<file>_scores.csv         mỗi dòng 1 người dùng (user_id), 30 cột điểm, tên cột = dish_id 1..30
Model phải có score(user_id) trả mảng 30 điểm (xem submissions\_template.py). Mặc định chấm trên dev;
--split test chỉ nhóm trưởng dùng được (cần data\private).
"""
import argparse
import ast
import itertools
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as ev
from interface import BENCH, K, load_bundle, load_queries

OUT, RES = BENCH / "outputs", BENCH / "results"


def parse_grid(items):
    grid = {}
    for it in items or []:
        name, _, vals = it.partition("=")
        grid[name.strip()] = [ast.literal_eval(v.strip()) for v in vals.split(",") if v.strip()]
    return grid


def metrics(model, data, queries):
    recs = {q.query_id: model.recommend(q, K) for q, _, _ in queries}
    res = ev.score(recs, queries, data)
    row = {"NDCG@5": res["score"], "P@5": res["precision"], "Hit@5": res["hit"], "violation": res["violation_rate"]}
    for g in ev.GROUPS:
        if f"ndcg_{g}" not in res:  # dữ liệu không có nhóm này (vd. Cookpad không có tình huống)
            continue
        sub = ev.score(recs, [x for x in queries if x[2] == g], data)
        row |= {f"NDCG_{g}": res[f"ndcg_{g}"], f"P@5_{g}": sub["precision"], f"Hit_{g}": sub["hit"]}
    return row


def fresh(cls, params, data):
    random.seed(0)
    np.random.seed(0)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(0)
    m = cls(**params)
    t = time.perf_counter()
    m.fit(data)
    return m, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--grid", action="append", help="tên_tham_số=giá,trị,...  (ví dụ k=3,5,10)")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    a = ap.parse_args()
    path = Path(a.file).resolve()
    cls = ev.load_model_class(path)
    data, queries = load_bundle(), load_queries(ev.queries_path(a.split))
    stem = path.stem
    (RES / stem).mkdir(parents=True, exist_ok=True)
    if not hasattr(cls, "score"):
        sys.exit("Model chưa có hàm score(user_id) trả 30 điểm. Xem submissions\\_template.py")

    grid = parse_grid(a.grid)
    if grid:
        rows = []
        for vals in itertools.product(*grid.values()):
            params = dict(zip(grid, vals))
            m, _ = fresh(cls, params, data)
            rows.append({**params, **metrics(m, data, queries)})
            print(params, round(rows[-1]["NDCG@5"], 3), flush=True)
        t = pd.DataFrame(rows).round(4)
        t.to_csv(RES / stem / f"tuning_{a.split}.csv", index=False)
        print(t.to_string(index=False))
        print(f"\nĐã lưu results\\{stem}\\tuning_{a.split}.csv. Chọn tham số ổn định rồi ghi vào __init__ làm giá trị mặc định.")
        return

    m, fit_s = fresh(cls, {}, data)
    S = np.array([np.asarray(m.score(u), float) for u in data.users.index])
    assert S.shape == (len(data.users), 30), f"score() phải trả 30 điểm, nhận {S.shape}"
    assert np.isfinite(S).all(), "score() có giá trị NaN/inf (thường do người dùng mới chưa có phương án dự phòng)"
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(S, index=data.users.index, columns=range(1, 31))
    df.index.name = "user_id"
    df.round(6).to_csv(OUT / f"{stem}_scores.csv", encoding="utf-8")
    row = {"model": cls.name, "author": cls.author, "fit_s": fit_s, **metrics(m, data, queries)}
    t = pd.DataFrame([row]).round(4)
    t.to_csv(RES / stem / f"metrics_{a.split}.csv", index=False)
    print(t.T.to_string(header=False))
    print(f"\nĐã lưu outputs\\{stem}_scores.csv và results\\{stem}\\metrics_{a.split}.csv")


if __name__ == "__main__":
    main()
