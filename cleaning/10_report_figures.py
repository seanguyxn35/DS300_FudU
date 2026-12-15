"""Sinh hình cho mục 3 (Dữ liệu) của báo cáo.

Đọc cleaning/manifest.csv (chỉ ảnh keep=True) và ghi:
  ../../báo cáo/figures/phan_bo_anh.pdf  (vector, dùng trong LaTeX)
  ../../báo cáo/figures/phan_bo_anh.png  (xem nhanh)
  ../../báo cáo/figures/phan_bo_anh_word.png  (khổ rộng cho file Word)

Chạy:  ..\\.venv\\Scripts\\python.exe 10_report_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "báo cáo" / "figures"

# Tên có dấu cho nhãn trục (label = tên thư mục ảnh).
TEN = {
    "Banh beo": "Bánh bèo", "Banh bot loc": "Bánh bột lọc", "Banh can": "Bánh căn",
    "Banh canh": "Bánh canh", "Banh chung": "Bánh chưng", "Banh cuon": "Bánh cuốn",
    "Banh duc": "Bánh đúc", "Banh gio": "Bánh giò", "Banh khot": "Bánh khọt",
    "Banh mi": "Bánh mì", "Banh pia": "Bánh pía", "Banh tet": "Bánh tét",
    "Banh trang nuong": "Bánh tráng nướng", "Banh xeo": "Bánh xèo",
    "Bun bo Hue": "Bún bò Huế", "Bun dau mam tom": "Bún đậu mắm tôm",
    "Bun mam": "Bún mắm", "Bun rieu": "Bún riêu", "Bun thit nuong": "Bún thịt nướng",
    "Ca kho to": "Cá kho tộ", "Canh chua": "Canh chua", "Cao lau": "Cao lầu",
    "Chao long": "Cháo lòng", "Com tam": "Cơm tấm", "Goi cuon": "Gỏi cuốn",
    "Hu tieu": "Hủ tiếu", "Mi quang": "Mì Quảng", "Nem chua": "Nem chua",
    "Pho": "Phở", "Xoi xeo": "Xôi xéo",
}
SPLITS = [("Train", "Train", "#2a78d6"),
          ("Validate", "Validate", "#eb6834"),
          ("Test", "Test", "#1baf7a")]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"


def main():
    t = load_counts()
    draw(t, (3.05, 4.6), 7.5, ["phan_bo_anh.pdf", "phan_bo_anh.png"])
    draw(t, (6.3, 5.4), 9.5, ["phan_bo_anh_word.png"])
    print("Đã ghi hình vào", OUT)
    tr = t["Train"]
    print(f"Train: max {tr.max()} ({tr.idxmax()}), min {tr.min()} ({tr.idxmin()}),"
          f" tỉ lệ {tr.max() / tr.min():.2f}")


def load_counts():
    m = pd.read_csv(HERE / "manifest.csv", low_memory=False)
    k = m[m["keep"] == True]  # noqa: E712
    t = (k.pivot_table(index="label", columns="split", values="path", aggfunc="count")
         .fillna(0).astype(int))
    t["total"] = t[[s for s, _, _ in SPLITS]].sum(axis=1)
    t = t.sort_values("total")            # lớn nhất ở trên cùng
    assert len(t) == 30, len(t)
    return t


def draw(t, figsize, fontsize, names):
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": fontsize,
        "pdf.fonttype": 42, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6,
    })
    fig, ax = plt.subplots(figsize=figsize)
    y = range(len(t))
    left = pd.Series(0, index=t.index)
    for col, name, color in SPLITS:
        ax.barh(y, t[col], left=left, height=0.72, color=color, label=name,
                edgecolor=SURFACE, linewidth=0.8)   # khe hở màu nền giữa các đoạn
        left = left + t[col]
    for i, total in enumerate(t["total"]):
        ax.text(total + 15, i, f"{total:,}".replace(",", "."), va="center",
                ha="left", fontsize=fontsize - 1, color=INK2)

    ax.set_yticks(list(y), [TEN[l] for l in t.index])
    ax.set_xlim(0, t["total"].max() * 1.12)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xlabel("Số ảnh sau làm sạch", color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{int(v):,}".replace(",", ".")))
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.legend(loc="lower right", frameon=False, fontsize=fontsize - 0.5, handlelength=1.2,
              borderaxespad=0.2)
    fig.tight_layout(pad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        fig.savefig(OUT / name, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
