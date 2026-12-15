"""Bước 4 (tùy chọn): CLIP - phát hiện ảnh không phải đồ ăn và ảnh nghi sai nhãn.

Kết quả CHỈ để review, không tự động loại. Lưới thumbnail ghi vào cleaning/review/.
"""
import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from utils import CLEANING, ROOT, contact_sheet, load_image, read_manifest, write_manifest

MODEL, PRETRAINED = "ViT-B-32", "laion2b_s34b_b79k"
EMB_FILE = CLEANING / "clip_emb.npy"
EMB_PATHS = CLEANING / "clip_paths.txt"  # thứ tự dòng của clip_emb.npy
REVIEW = CLEANING / "review"
FOOD_PROMPTS = [
    "a photo of food", "a photo of a dish", "a bowl of noodle soup",
    "a plate of Vietnamese food", "a photo of cakes or snacks",
]
NONFOOD_PROMPTS = [
    "a photo of text", "a logo", "a restaurant menu", "a photo of people",
    "a restaurant interior", "a screenshot of a website", "an infographic",
    "a photo of a street", "a cartoon illustration",
]
KNN = 10
MISLABEL_MARGIN = -0.05  # gần centroid class khác hơn class mình ít nhất 0.05
MISLABEL_KNN = 1         # tối đa 1/10 láng giềng cùng nhãn


class Images(Dataset):
    def __init__(self, paths, preprocess):
        self.paths, self.preprocess = list(paths), preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.preprocess(load_image(ROOT / self.paths[i], draft_size=(256, 256)))


@torch.no_grad()
def main():
    df = read_manifest()
    ok = df.index[~df["is_corrupt"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(MODEL)

    if EMB_FILE.exists():
        emb = np.load(EMB_FILE)
    else:
        loader = DataLoader(Images(df.loc[ok, "path"], preprocess), batch_size=64, num_workers=2)
        chunks = []
        for x in tqdm(loader, desc=f"CLIP ({device})"):
            with torch.autocast(device, enabled=device == "cuda"):
                f = model.encode_image(x.to(device))
            chunks.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        emb = np.concatenate(chunks).astype(np.float32)
        np.save(EMB_FILE, emb)
        EMB_PATHS.write_text("\n".join(df.loc[ok, "path"]), encoding="utf-8")

    # --- Zero-shot: food vs non-food
    text = tokenizer(FOOD_PROMPTS + NONFOOD_PROMPTS).to(device)
    t = torch.nn.functional.normalize(model.encode_text(text).float(), dim=-1).cpu().numpy()
    probs = torch.softmax(torch.from_numpy(100 * emb @ t.T), dim=1).numpy()
    p_nonfood = probs[:, len(FOOD_PROMPTS):].sum(1)
    top_nonfood = np.array(NONFOOD_PROMPTS)[probs[:, len(FOOD_PROMPTS):].argmax(1)]

    # --- Nghi sai nhãn: centroid từng class (tính trên Train) + kNN
    labels = df.loc[ok, "label"].to_numpy()
    is_train = (df.loc[ok, "split"] == "Train").to_numpy()
    classes = np.unique(labels)
    cent = np.stack([emb[(labels == c) & is_train].mean(0) for c in classes])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    sims = emb @ cent.T
    own = sims[np.arange(len(ok)), np.searchsorted(classes, labels)]
    sims_other = sims.copy()
    sims_other[np.arange(len(ok)), np.searchsorted(classes, labels)] = -1
    best_other = sims_other.argmax(1)

    knn_same = np.empty(len(ok), dtype=np.int16)
    emb_t = torch.from_numpy(emb).to(device)
    for s in range(0, len(ok), 1024):
        sim = emb_t[s:s + 1024] @ emb_t.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
        nn_idx = sim.topk(KNN, dim=1).indices.cpu().numpy()
        knn_same[s:s + 1024] = (labels[nn_idx] == labels[s:s + 1024, None]).sum(1)

    df["clip_p_nonfood"] = np.nan
    df.loc[ok, "clip_p_nonfood"] = p_nonfood.round(3)
    df["clip_top_nonfood"] = ""
    df.loc[ok, "clip_top_nonfood"] = top_nonfood
    df["clip_margin"] = np.nan
    df.loc[ok, "clip_margin"] = (own - sims_other.max(1)).round(4)
    df["clip_nearest_other"] = ""
    df.loc[ok, "clip_nearest_other"] = classes[best_other]
    df["clip_knn_same"] = np.nan
    df.loc[ok, "clip_knn_same"] = knn_same
    df["flag_nonfood"] = df["clip_p_nonfood"] > 0.5
    # margin < 0 & kNN <= 2 gắn cờ ~2.8k ảnh, chủ yếu các món nước CLIP khó phân biệt -> siết lại
    df["flag_mislabel"] = (df["clip_margin"] < MISLABEL_MARGIN) & (df["clip_knn_same"] <= MISLABEL_KNN)
    write_manifest(df)

    print(f"Nghi không phải đồ ăn (p_nonfood > 0.5): {df['flag_nonfood'].sum()}")
    print(df.loc[df["flag_nonfood"], "clip_top_nonfood"].value_counts().to_string())
    print(f"\nNghi sai nhãn (margin < {MISLABEL_MARGIN} và kNN cùng nhãn <= "
          f"{MISLABEL_KNN}/{KNN}): {df['flag_mislabel'].sum()}")
    print(df[df["flag_mislabel"]].groupby(["label", "clip_nearest_other"]).size()
          .sort_values(ascending=False).head(15).to_string())

    # --- Lưới thumbnail để review
    for old in REVIEW.glob("flag_*.jpg"):
        old.unlink()
    for flag, sort_col, asc in [("flag_nonfood", "clip_p_nonfood", False),
                                ("flag_mislabel", "clip_margin", True)]:
        sub = df[df[flag]].sort_values(sort_col, ascending=asc)
        for k in range(0, len(sub), 64):
            part = sub.iloc[k:k + 64]
            caps = [f"{r.split[0]} {r.label}\n{r.filename} " +
                    (f"{r.clip_top_nonfood[:14]} {r.clip_p_nonfood:.2f}" if flag == "flag_nonfood"
                     else f"->{r.clip_nearest_other}")
                    for r in part.itertuples()]
            contact_sheet(part["path"].tolist(), caps, REVIEW / f"{flag}_{k // 64:02d}.jpg")


if __name__ == "__main__":
    main()
