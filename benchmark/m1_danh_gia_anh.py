# -*- coding: utf-8 -*-
r"""M1 - Đánh giá truy vấn bằng ảnh trên embedding CLIP (Precision@K, mAP) + sinh ví dụ ảnh -> top 5 món.

Chạy (trong thư mục benchmark\ của gói thành viên):
    python m1_danh_gia_anh.py                 # kết quả vào results\m1\
    python m1_danh_gia_anh.py --faiss         # dùng FAISS IndexFlatIP nếu đã cài (kết quả tương đương numpy)

Quy ước đánh giá:
  - Kho tìm kiếm (gallery) = ảnh Train; truy vấn = ảnh Test. Validate chỉ dùng để chọn k, không dùng để báo cáo.
  - Ảnh liên quan = cùng món (label) với ảnh truy vấn.
  - mAP tính trên toàn bộ danh sách xếp hạng của kho Train (AP trung bình theo các ảnh truy vấn).
  - 'Món tương tự' (cấp món): món liên quan = cùng loai_mon trong dishes.csv. Đây là QUY ƯỚC thay thế vì chưa có đáp án gốc.
"""
import argparse, json, html, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--public", default="data/public"); ap.add_argument("--out", default="results/m1")
ap.add_argument("--faiss", action="store_true"); ap.add_argument("--img-root", default="../../DATASET")
args = ap.parse_args()
PUB, OUT = Path(args.public), Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

labels = (PUB / "labels.txt").read_text(encoding="utf-8").splitlines()
lab_pos = {l: i for i, l in enumerate(labels)}
dishes = pd.read_csv(PUB / "dishes.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("label").loc[labels]
idx = pd.read_csv(PUB / "image_index.csv", encoding="utf-8-sig", dtype=str)
E = np.load(PUB / "image_emb.npy").astype(np.float32)
D = np.load(PUB / "dish_emb.npy").astype(np.float32)
y = np.array([lab_pos[l] for l in idx["label"]]); sp = idx["split"].to_numpy(); paths = idx["path"].to_numpy()
G, yG, pG = E[sp == "Train"], y[sp == "Train"], paths[sp == "Train"]

# ---- tìm kiếm: FAISS (nếu có) hoặc numpy chính xác (cùng kết quả với IndexFlatIP vì vector đã chuẩn hóa L2)
_faiss = None
if args.faiss:
    try:
        import faiss; _faiss = faiss.IndexFlatIP(G.shape[1]); _faiss.add(G); print("Dùng FAISS IndexFlatIP")
    except Exception as e:
        print("Không dùng được FAISS (", e, ") -> numpy")
def topk(Q, k):
    if _faiss is not None:
        s, i = _faiss.search(Q, k); return s, i
    s = Q @ G.T; i = np.argpartition(-s, k - 1, axis=1)[:, :k]; ss = np.take_along_axis(s, i, 1)
    o = np.argsort(-ss, axis=1); return np.take_along_axis(ss, o, 1), np.take_along_axis(i, o, 1)

# ---- 1. chọn k cho kNN (phiếu bầu theo ảnh) trên Validate
def vote(sims, nn, k, power=1.0):
    out = np.zeros((nn.shape[0], len(labels)))
    for j in range(k):
        np.add.at(out, (np.arange(nn.shape[0]), yG[nn[:, j]]), np.maximum(sims[:, j], 0) ** power)
    return out
V = E[sp == "Validate"]; yV = y[sp == "Validate"]
sV, nV = topk(V, 100)
tuning = {"centroid (dish_emb)": float((np.argmax(V @ D.T, 1) == yV).mean())}
for k in (1, 3, 5, 10, 20, 50, 100): tuning[f"kNN ảnh k={k}"] = float((vote(sV, nV, k).argmax(1) == yV).mean())
best_k = max([1, 3, 5, 10, 20, 50, 100], key=lambda k: tuning[f"kNN ảnh k={k}"])

# ---- 2. truy vấn ảnh trên Test: P@K, mAP (toàn bộ xếp hạng)
T = E[sp == "Test"]; yT = y[sp == "Test"]; pT = paths[sp == "Test"]
Ks = (1, 5, 10, 20); P = {k: [] for k in Ks}; AP = []; top1sim = []; APk = {10: [], 20: []}
for a in range(0, len(T), 400):
    q = T[a:a + 400]; s = q @ G.T; o = np.argsort(-s, axis=1); rel = (yG[o] == yT[a:a + 400, None])
    for k in Ks: P[k].append(rel[:, :k].mean(1))
    cum = rel.cumsum(1); prec = cum / (np.arange(rel.shape[1]) + 1)
    AP.append((prec * rel).sum(1) / np.maximum(rel.sum(1), 1)); top1sim.append(s.max(1))
    for k in (10, 20): APk[k].append((prec[:, :k] * rel[:, :k]).sum(1) / np.minimum(k, np.maximum(rel.sum(1), 1)))
P = {k: np.concatenate(v) for k, v in P.items()}; AP = np.concatenate(AP); top1sim = np.concatenate(top1sim)
metrics = {"so_anh_truy_van_Test": int(len(T)), "so_anh_kho_Train": int(len(G)), "k_knn_chon_tren_Validate": int(best_k),
           **{f"P@{k}": float(P[k].mean()) for k in Ks}, "mAP": float(AP.mean()),
           **{f"mAP@{k}": float(np.concatenate(APk[k]).mean()) for k in (10, 20)}}
robust = top1sim < 0.95   # bỏ các truy vấn gần như trùng ảnh trong kho (nghi trùng lặp)
metrics["ti_le_truy_van_co_anh_gan_trung_(cos>=0.95)"] = float((~robust).mean())
metrics["P@5_chi_tinh_anh_khong_gan_trung"] = float(P[5][robust].mean()); metrics["mAP_chi_tinh_anh_khong_gan_trung"] = float(AP[robust].mean())

# ---- 3. phân loại món: centroid so với kNN ảnh (Test)
sT, nT = topk(T, max(best_k, 1))
pred_c = np.argmax(T @ D.T, 1); pred_k = vote(sT, nT, best_k).argmax(1)
metrics["top1_centroid"] = float((pred_c == yT).mean()); metrics["top1_kNN_anh"] = float((pred_k == yT).mean())
S = T @ D.T; metrics["top3_centroid"] = float((np.argsort(-S, 1)[:, :3] == yT[:, None]).any(1).mean())
metrics["top5_centroid"] = float((np.argsort(-S, 1)[:, :5] == yT[:, None]).any(1).mean())

# ---- 4. theo từng món + cặp dễ nhầm
rows = []
for j, l in enumerate(labels):
    m = yT == j
    rows.append(dict(label=l, ten_mon=dishes.loc[l, "ten_mon"], loai_mon=dishes.loc[l, "loai_mon"], so_anh_test=int(m.sum()),
                     P5=float(P[5][m].mean()), AP=float(AP[m].mean()), top1_centroid=float((pred_c[m] == j).mean())))
per = pd.DataFrame(rows).sort_values("AP"); per.to_csv(OUT / "anh_theo_mon.csv", index=False, encoding="utf-8-sig")
conf = pd.crosstab(pd.Series([labels[i] for i in yT], name="that"), pd.Series([labels[i] for i in pred_c], name="doan"))
pairs = [(a, b, int(conf.loc[a, b])) for a in conf.index for b in conf.columns if a != b and conf.loc[a, b] > 0]
pairs = sorted(pairs, key=lambda t: -t[2])[:10]
pd.DataFrame(pairs, columns=["mon_that", "bi_doan_nham_thanh", "so_anh"]).to_csv(OUT / "anh_cap_de_nham.csv", index=False, encoding="utf-8-sig")

# ---- 5. 'món tương tự' cấp món (quy ước: cùng loai_mon)
cat = dishes["loai_mon"].to_numpy(); Sx = S.copy(); Sx[np.arange(len(T)), yT] = -9   # bỏ chính món đúng
top5 = np.argsort(-Sx, 1)[:, :5]; hit = (cat[top5] == cat[yT][:, None]).mean(1)
rand = np.mean([(np.sum(cat == cat[j]) - 1) / 29 for j in yT])
metrics["mon_tuong_tu_P@5_cung_loai_mon"] = float(hit.mean()); metrics["mon_tuong_tu_P@5_ngau_nhien_ky_vong"] = float(rand)

# ---- 6. ví dụ ảnh -> top 5 món (quy tắc chọn cố định, không chọn ảnh đẹp)
dc = D / np.linalg.norm(D, axis=1, keepdims=True)
rep_img = {}   # ảnh đại diện mỗi món = ảnh Train gần tâm nhất
for j, l in enumerate(labels):
    m = np.where(yG == j)[0]; rep_img[l] = pG[m[np.argmax(G[m] @ dc[j])]]
def example(ti, note):
    q = T[ti]; s = dc @ q; order = [j for j in np.argsort(-s) if j != yT[ti]][:5]; true = labels[yT[ti]]
    top_all = np.argsort(-s)[:5]
    return dict(ghi_chu=note, anh_truy_van=str(pT[ti]), mon_that=true, ten_mon_that=dishes.loc[true, "ten_mon"], top1_la_mon_that=bool(np.argmax(s) == yT[ti]),
                cos_mon_that=float(s[yT[ti]]), thu_hang_mon_that=int(np.where(np.argsort(-s) == yT[ti])[0][0] + 1),
                top5_mon_tuong_tu=[dict(hang=r + 1, label=labels[j], ten_mon=dishes.loc[labels[j], "ten_mon"], loai_mon=dishes.loc[labels[j], "loai_mon"],
                                        vi_chinh=dishes.loc[labels[j], "vi_chinh"], cos=float(s[j]), anh_dai_dien=str(rep_img[labels[j]])) for r, j in enumerate(order)])
exs, used = [], set()
for c in dishes["loai_mon"].value_counts().index:             # mỗi loại món 1 ví dụ: món đầu tiên theo labels.txt, ảnh Test đầu tiên theo file
    lab = next(l for l in labels if dishes.loc[l, "loai_mon"] == c)
    ti = int(np.where(yT == lab_pos[lab])[0][0]); exs.append(example(ti, f"loại món '{c}': ảnh Test đầu tiên của '{lab}'")); used.add(lab)
    if len(exs) == 4: break
worst = per.iloc[0]["label"]; exs.append(example(int(np.where(yT == lab_pos[worst])[0][0]), f"TRƯỜNG HỢP KHÓ: món có AP thấp nhất ('{worst}')"))
(OUT / "vi_du.json").write_text(json.dumps(exs, ensure_ascii=False, indent=1), encoding="utf-8")

def card(e):
    root = args.img_root.rstrip("/")
    h = f'<section><h3>{html.escape(e["ghi_chu"])}</h3><div class=row><figure><img src="{root}/{e["anh_truy_van"]}"><figcaption>Ảnh truy vấn<br>{html.escape(e["ten_mon_that"])} (thật)</figcaption></figure><span class=arr>→</span>'
    for r in e["top5_mon_tuong_tu"]:
        h += f'<figure><img src="{root}/{r["anh_dai_dien"]}"><figcaption>#{r["hang"]} {html.escape(r["ten_mon"])}<br><small>{html.escape(r["loai_mon"])} · cos {r["cos"]:.3f}</small></figcaption></figure>'
    return h + f'</div><p class=n>Món thật xếp hạng {e["thu_hang_mon_that"]} theo cosine tới tâm món; danh sách trên đã <b>bỏ món thật</b> để chỉ còn các món tương tự.</p></section>'
(OUT / "vi_du.html").write_text('<meta charset=utf-8><style>body{font-family:sans-serif;margin:24px}.row{display:flex;gap:10px;align-items:center}figure{margin:0;width:150px;text-align:center;font-size:13px}img{width:150px;height:150px;object-fit:cover;border-radius:8px}.arr{font-size:28px}.n{color:#555;font-size:13px}</style><h2>M1: ảnh → top 5 món tương tự</h2><p>Đặt thư mục dữ liệu ảnh đúng với đường dẫn <code>' + html.escape(args.img_root) + '</code> (hoặc chạy lại với <code>--img-root</code>) để hiện ảnh.</p>' + "".join(card(e) for e in exs), encoding="utf-8")

json.dump({"chon_k_tren_Validate": tuning, "metrics_Test": metrics}, open(OUT / "anh_metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"chon_k_tren_Validate": {k: round(v, 4) for k, v in tuning.items()}}, ensure_ascii=False, indent=1))
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, ensure_ascii=False, indent=1))
print("\n10 món có AP thấp nhất:"); print(per.head(10)[["label", "so_anh_test", "P5", "AP", "top1_centroid"]].round(3).to_string(index=False))
print("\ncặp dễ nhầm:", pairs[:6])
