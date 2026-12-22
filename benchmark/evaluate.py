r"""Chấm mọi model trong submissions/ bằng cùng dữ liệu, cùng truy vấn, cùng chỉ số.

    ..\.venv\Scripts\python.exe evaluate.py                                # chấm tất cả trên dev
    ..\.venv\Scripts\python.exe evaluate.py --only submissions\an_m3.py    # chỉ chấm 1 file (tự kiểm tra)
    ..\.venv\Scripts\python.exe evaluate.py --split test                   # NHÓM TRƯỞNG: chấm chính thức trên test

Mỗi file chạy trong 1 tiến trình riêng (file lỗi không làm hỏng cả lượt chấm).
Kết quả: results/<split>/<file>.json và results/leaderboard_<split>.md / .csv
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from interface import BENCH, K, PRIVATE, PUBLIC, Recommender, load_bundle, load_queries

SUBMISSIONS = BENCH / "submissions"
RESULTS = BENCH / "results"
GROUPS = ["warm", "cold", "scenario"]
GROUP_NAMES = {"warm": "người dùng cũ", "cold": "người dùng mới", "scenario": "tình huống"}
TIMEOUT_S = 900       # tổng thời gian tối đa cho 1 file
FIT_LIMIT_S = 300     # fit() quá mức này bị gắn cờ
MS_LIMIT = 200        # trung bình recommend() quá mức này bị gắn cờ
N_BOOT = 1000


def queries_path(split):
    return (PUBLIC if split == "dev" else PRIVATE) / f"queries_{split}.csv"


# ---------------------------------------------------------------- chỉ số

def ndcg_at_k(ranked, gains, k=K):
    dcg = sum(gains.get(lab, 0.0) / math.log2(i + 2) for i, lab in enumerate(ranked[:k]))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def score(recs, queries, data):
    rows = []
    for q, gains, group in queries:
        seen, clean, invalid, excluded = set(), [], 0, 0
        for lab in recs.get(q.query_id, [])[:K]:  # cắt top-K trước: món sai/bị loại trừ vẫn chiếm chỗ
            if lab not in data.dishes.index:
                invalid += 1
            elif lab in seen:
                continue
            elif lab in q.exclude:
                excluded += 1
            else:
                clean.append(lab)
            seen.add(lab)
        top = clean[:K]
        hits = sum(lab in gains for lab in top)
        rows.append({"group": group, "ndcg": ndcg_at_k(top, gains), "precision": hits / K,
                     "recall": hits / len(gains), "hit": float(hits > 0), "n_top": len(top),
                     "violations": sum(data.violates(lab, q) for lab in top),
                     "invalid": invalid, "excluded": excluded, "items": top})
    df = pd.DataFrame(rows)
    by_group = {g: df[df.group == g] for g in GROUPS if (df.group == g).any()}
    nd = [f["ndcg"].to_numpy() for f in by_group.values()]
    rng = np.random.default_rng(0)  # bootstrap trong từng nhóm rồi lấy trung bình các nhóm
    boot = np.mean([[a[rng.integers(0, len(a), len(a))].mean() for a in nd] for _ in range(N_BOOT)], axis=1)
    out = {
        "score": float(np.mean([a.mean() for a in nd])),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_queries": len(df),
        "precision": float(df.precision.mean()), "recall": float(df.recall.mean()), "hit": float(df.hit.mean()),
        "coverage": len({lab for items in df["items"] for lab in items}) / len(data.labels),
        "violation_rate": float(df.violations.sum() / max(1, df.n_top.sum())),
        "short_lists": int((df.n_top < K).sum()),
        "invalid_labels": int(df.invalid.sum()), "excluded_returned": int(df.excluded.sum()),
    }
    for g, f in by_group.items():
        out[f"ndcg_{g}"] = float(f.ndcg.mean())
        out[f"n_{g}"] = len(f)
    return out


def quick_eval(model, split="dev", data=None):
    """Chấm nhanh 1 model ngay trong notebook/script (không tách tiến trình), để thử tham số.

        from evaluate import quick_eval
        from submissions.an_m3 import Model
        print(quick_eval(Model())["score"])
    """
    data = data if data is not None else load_bundle()
    queries = load_queries(queries_path(split))
    model.fit(data)
    recs = {q.query_id: [str(x) for x in (model.recommend(q, K) or [])] for q, _, _ in queries}
    return score(recs, queries, data)


# ---------------------------------------------------------------- chạy 1 file (tiến trình con)

def load_model_class(path):
    spec = importlib.util.spec_from_file_location(f"submission_{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, "Model", None)
    if cls is None or not (isinstance(cls, type) and issubclass(cls, Recommender)):
        raise TypeError("File phải có class Model(Recommender)")
    return cls


def run_worker(path, split, out):
    import random
    result = {"file": Path(path).name, "status": "OK"}
    try:
        data = load_bundle()
        queries = load_queries(queries_path(split))
        cls = load_model_class(path)
        result |= {"name": cls.name, "author": cls.author}
        random.seed(0)
        np.random.seed(0)
        if "torch" in sys.modules:
            sys.modules["torch"].manual_seed(0)
        model = cls()
        t = time.perf_counter()
        model.fit(data)
        result["fit_s"] = time.perf_counter() - t
        recs = {}
        t = time.perf_counter()
        for q, _, _ in queries:
            items = model.recommend(q, K)
            recs[q.query_id] = [str(x) for x in (items or [])]
        result["ms_per_query"] = 1000 * (time.perf_counter() - t) / len(queries)
        result |= score(recs, queries, data)
    except Exception as e:  # noqa: BLE001
        result |= {"status": "LỖI", "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()[-2000:]}
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- chạy tất cả + bảng xếp hạng

def run_one(path, split):
    out = RESULTS / split / f"{path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    env = os.environ | {"PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "4"}
    t = time.perf_counter()
    try:
        proc = subprocess.run([sys.executable, __file__, "--worker", str(path), "--split", split, "--out", str(out)],
                              cwd=BENCH, env=env, timeout=TIMEOUT_S, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if not out.exists():
            res = {"file": path.name, "status": "LỖI", "error": (proc.stderr or proc.stdout)[-1500:]}
        else:
            res = json.loads(out.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        res = {"file": path.name, "status": "QUÁ GIỜ", "error": f"chạy quá {TIMEOUT_S}s"}
    res["wall_s"] = time.perf_counter() - t
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def flags(r):
    f = []
    if r.get("violation_rate", 0) > 0:
        f.append(f"vi phạm ràng buộc {r['violation_rate']:.1%}")
    if r.get("excluded_returned"):
        f.append(f"trả món bị loại trừ ×{r['excluded_returned']}")
    if r.get("invalid_labels"):
        f.append(f"label sai ×{r['invalid_labels']}")
    if r.get("short_lists"):
        f.append(f"thiếu món ở {r['short_lists']} truy vấn")
    if r.get("fit_s", 0) > FIT_LIMIT_S:
        f.append(f"fit {r['fit_s']:.0f}s > {FIT_LIMIT_S}s")
    if r.get("ms_per_query", 0) > MS_LIMIT:
        f.append(f"{r['ms_per_query']:.0f} ms/truy vấn > {MS_LIMIT}")
    return "; ".join(f)


def leaderboard(results, split):
    info = json.loads((PUBLIC / "VERSION.json").read_text(encoding="utf-8"))
    ok = sorted([r for r in results if r["status"] == "OK"], key=lambda r: -r["score"])
    bad = [r for r in results if r["status"] != "OK"]
    rows = []
    for rank, r in enumerate(ok, 1):
        rows.append({
            "Hạng": rank, "File": r["file"], "Model": r.get("name", ""), "Tác giả": r.get("author", ""),
            "Điểm (NDCG@5)": f"{r['score']:.3f}", "CI 95%": f"{r['ci95'][0]:.3f}–{r['ci95'][1]:.3f}",
            **{f"NDCG {GROUP_NAMES[g]}": f"{r[f'ndcg_{g}']:.3f}" if f"ndcg_{g}" in r else "–" for g in GROUPS},
            "P@5": f"{r['precision']:.3f}", "R@5": f"{r['recall']:.3f}", "Hit@5": f"{r['hit']:.3f}",
            "Độ phủ": f"{r['coverage']:.0%}", "Vi phạm": f"{r['violation_rate']:.1%}",
            "fit (s)": f"{r['fit_s']:.1f}", "ms/truy vấn": f"{r['ms_per_query']:.1f}", "Ghi chú": flags(r)})
    for r in bad:
        rows.append({"Hạng": "–", "File": r["file"], "Model": r.get("name", ""), "Tác giả": r.get("author", ""),
                     "Ghi chú": f"{r['status']}: {r.get('error', '').strip().splitlines()[-1] if r.get('error') else ''}"})
    table = pd.DataFrame(rows).fillna("")
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"leaderboard_{split}.csv", index=False, encoding="utf-8-sig")

    n = {g: ok[0].get(f"n_{g}", 0) for g in GROUPS} if ok else {}
    lines = [f"# Bảng xếp hạng: {split}", "",
             f"- Dữ liệu: **{info['nguon']}**, dựng ngày {info['ngay_dung']}, {info['so_nguoi_dung']} người dùng.",
             "- Số truy vấn: " + ", ".join(f"{GROUP_NAMES[g]} {n.get(g, 0)}" for g in GROUPS) + ".",
             f"- **Điểm** = trung bình NDCG@5 của {sum(v > 0 for v in n.values())} nhóm truy vấn có dữ liệu (mỗi nhóm nặng như nhau).",
             "- Hai model có **CI 95% chồng nhau** thì chưa thể kết luận model nào tốt hơn.",
             "- **Vi phạm** phải là 0%: gợi ý món trái chế độ chay, dị ứng hoặc vượt ngân sách.", ""]
    if info["nguon"] == "GIẢ LẬP":
        lines += ["> ⚠️ Dữ liệu người dùng là **giả lập**, chỉ dùng để phát triển và kiểm tra code. "
                  "Không dùng kết quả này để kết luận trong báo cáo.", ""]
    cols = list(table.columns)
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    md = RESULTS / f"leaderboard_{split}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--only", nargs="*", help="chỉ chấm các file này")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return run_worker(args.worker, args.split, args.out)

    if not queries_path(args.split).exists():
        sys.exit(f"Không thấy {queries_path(args.split)}. "
                 + ("Đáp án test chỉ nhóm trưởng có." if args.split == "test" else "Chạy build_data.py trước."))
    files = [Path(f).resolve() for f in args.only] if args.only else \
        sorted(p for p in SUBMISSIONS.glob("*.py") if not p.name.startswith("_"))
    results = []
    for f in files:
        print(f"Chấm {f.name} ...", flush=True)
        r = run_one(f, args.split)
        msg = f"điểm {r['score']:.3f}" if r["status"] == "OK" else f"{r['status']}: {r.get('error', '')[-300:]}"
        print(f"   {msg}  ({r['wall_s']:.0f}s)", flush=True)
        results.append(r)
    if args.only:  # giữ kết quả cũ của các file khác trong bảng xếp hạng
        names = {r["file"] for r in results}
        for old in sorted((RESULTS / args.split).glob("*.json")):
            r = json.loads(old.read_text(encoding="utf-8"))
            if r["file"] not in names and (SUBMISSIONS / r["file"]).exists():
                results.append(r)
    table, md = leaderboard(results, args.split)
    show = [c for c in ["Hạng", "File", "Điểm (NDCG@5)", "CI 95%", "NDCG người dùng cũ", "NDCG người dùng mới",
                        "NDCG tình huống", "Vi phạm", "Ghi chú"] if c in table]
    print("\n" + table[show].to_string(index=False))
    print(f"\nĐã lưu {md}")


if __name__ == "__main__":
    main()
