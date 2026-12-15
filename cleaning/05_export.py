"""Bước 5: Quyết định cuối + export Images_clean/ và quarantine/.

- Test đóng băng: mọi ảnh Test đều được export (chỉ convert định dạng nếu cần).
- Train/Val: loại theo các lý do tự động ở bước 1-3 + quyết định tay trong manual_review.csv.
- Ảnh bị gắn cờ review (mờ, nhỏ, non-food, nghi sai nhãn) vẫn được giữ nếu chưa có quyết định tay;
  danh sách nằm trong review_todo.csv để điền cột decision (drop/keep) rồi lưu thành manual_review.csv.
"""
import shutil

import pandas as pd
from tqdm import tqdm

from utils import CLEAN, CLEANING, QUARANTINE, ROOT, load_image, read_manifest, write_manifest

# Ngưỡng chọn từ phân phối thực tế (xem output bước 1-2 và cleaning/review/)
MIN_SIDE_DROP = 100     # cạnh ngắn < 100px -> loại
MIN_SIDE_REVIEW = 224   # 100-223px -> review
ASPECT_REVIEW = 3.0     # banner 1170x300 nhưng vẫn đúng món -> review thay vì loại
BLANK_STD = 8.0         # ảnh gần như một màu
BLUR_QUANTILE = 0.02    # 2% Laplacian thấp nhất -> review

MANUAL = CLEANING / "manual_review.csv"
TODO = CLEANING / "review_todo.csv"


def auto_reason(r, blur_thr):
    if r.is_corrupt:
        return "corrupt"
    if r.min_side < MIN_SIDE_DROP:
        return "too_small"
    if r.gray_std < BLANK_STD:
        return "blank"
    if r.dup_reason:
        return r.dup_reason
    return ""


def review_flags(r, blur_thr):
    flags = []
    if MIN_SIDE_DROP <= r.min_side < MIN_SIDE_REVIEW:
        flags.append("small")
    if r.aspect > ASPECT_REVIEW:
        flags.append("wide")
    if r.lap_var < blur_thr:
        flags.append("blur")
    if getattr(r, "flag_nonfood", False) is True:
        flags.append("nonfood")
    if getattr(r, "flag_mislabel", False) is True:
        flags.append("mislabel")
    return ",".join(flags)


def needs_reencode(r):
    # n_frames > 1: JPEG dạng MPO (kèm ảnh phụ) -> ghi lại thành JPEG đơn
    return (r.real_format != "JPEG" or r.mode != "RGB" or r.exif_orientation != 1
            or r.n_frames > 1)


def export_one(r, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = ROOT / r.path
    if r.is_corrupt or not needs_reencode(r):
        shutil.copy2(src, dst)  # JPEG RGB chuẩn: copy nguyên bytes, không nén lại
    else:
        load_image(src).save(dst, "JPEG", quality=95)


def main():
    df = read_manifest()
    for col in ("flag_nonfood", "flag_mislabel"):
        if col in df:
            df[col] = df[col].astype(str).eq("True")
    df["dup_reason"] = df["dup_reason"].fillna("")
    blur_thr = df["lap_var"].astype(float).quantile(BLUR_QUANTILE)

    df["auto_reason"] = [auto_reason(r, blur_thr) for r in df.itertuples()]
    df["review_flags"] = [review_flags(r, blur_thr) for r in df.itertuples()]

    df["manual_decision"] = ""
    if MANUAL.exists():
        man = pd.read_csv(MANUAL, keep_default_na=False).set_index("path")["decision"]
        df["manual_decision"] = df["path"].map(man).fillna("").str.strip().str.lower()

    is_test = df["split"] == "Test"
    df["drop_reason"] = df["auto_reason"]
    df.loc[(df["drop_reason"] == "") & (df["manual_decision"] == "drop"), "drop_reason"] = "manual"
    df.loc[df["manual_decision"] == "keep", "drop_reason"] = ""
    df.loc[is_test, "drop_reason"] = ""  # Test đóng băng
    df["test_issue"] = ""
    df.loc[is_test, "test_issue"] = (df.loc[is_test, "auto_reason"] + " " +
                                     df.loc[is_test, "review_flags"]).str.strip()
    df["keep"] = df["drop_reason"] == ""
    write_manifest(df)

    todo = df[(df["review_flags"] != "") & df["keep"] & ~is_test]
    todo[["path", "split", "label", "review_flags", "lap_var", "min_side",
          "clip_p_nonfood", "clip_nearest_other"]
         ].assign(decision="", note="").to_csv(TODO, index=False, encoding="utf-8")

    for out in (CLEAN, QUARANTINE):
        if out.exists():
            shutil.rmtree(out)
    for r in tqdm(df.itertuples(), total=len(df), desc="export"):
        if r.keep:
            export_one(r, CLEAN / r.split / r.label / r.filename)
        else:
            export_one(r, QUARANTINE / r.drop_reason / f"{r.split}_{r.label}_{r.filename}")

    print(f"Giữ: {df['keep'].sum()}  | Loại: {(~df['keep']).sum()}")
    print(df.loc[~df["keep"], "drop_reason"].value_counts().to_string())
    print(f"\nTrain/Val cần review tay: {len(todo)} -> {TODO.name}")
    print(f"Ảnh Test có vấn đề (chỉ báo cáo): {(df['test_issue'] != '').sum()}")
    print(f"Ảnh được convert lại sang JPEG RGB: {sum(needs_reencode(r) and not r.is_corrupt for r in df[df['keep']].itertuples())}")


if __name__ == "__main__":
    main()
