"""Bước 7: Sinh cleaning/review.html - trang review ảnh bị gắn cờ, mở trực tiếp bằng trình duyệt.

Click ảnh để đánh dấu loại -> bấm "Tải manual_review.csv" -> lưu vào cleaning/ -> chạy lại 05_export.py.
"""
import json

from utils import CLEANING, read_manifest

FLAG_ORDER = ["nonfood", "mislabel", "blur", "small", "wide"]
SORT = {"nonfood": ("clip_p_nonfood", False), "mislabel": ("clip_margin", True),
        "blur": ("lap_var", True), "small": ("min_side", True), "wide": ("aspect", False)}

HTML = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Review ảnh 30VNFoods</title>
<style>
:root{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--muted:#52514e;--line:#e4e3df;--drop:#e34948;--keep:#1baf7a;--acc:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#242422;--ink:#f0efec;--muted:#c3c2b7;--line:#3a3a37}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
header h1{font-size:16px;margin:0 12px 0 0}
.tab{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:6px 10px;border-radius:6px;cursor:pointer}
.tab.on{border-color:var(--acc);box-shadow:inset 0 -2px 0 var(--acc)}
.sp{flex:1}.stat{color:var(--muted)}
button.main{background:var(--acc);color:#fff;border:0;padding:7px 12px;border-radius:6px;cursor:pointer}
.help{padding:8px 16px;color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;padding:12px 16px 40px}
.card{background:var(--card);border:3px solid var(--line);border-radius:8px;overflow:hidden;cursor:pointer;user-select:none}
.card.drop{border-color:var(--drop)}.card.drop img{opacity:.45}
.card.keep{border-color:var(--keep)}
.card img{width:100%;height:200px;object-fit:contain;background:#0001;display:block}
.meta{padding:6px 8px;font-size:12px}.meta b{font-size:13px}.meta .m{color:var(--muted)}
.badge{display:inline-block;font-size:11px;font-weight:600;padding:1px 6px;border-radius:4px;margin-top:3px}
.badge.drop{background:var(--drop);color:#fff}.badge.keep{background:var(--keep);color:#fff}
a.open{color:var(--acc);font-size:11px}
</style></head><body>
<header><h1>Review ảnh</h1><span id="tabs"></span><span class="sp"></span>
<span class="stat" id="stat"></span><button class="main" id="dl">Tải manual_review.csv</button></header>
<div class="help">Click 1 lần = <b style="color:var(--drop)">LOẠI</b>, click lần 2 = <b style="color:var(--keep)">GIỮ (đã xem)</b>, click lần 3 = bỏ chọn.
Ảnh chưa chọn sẽ được giữ. Tiến độ tự lưu trong trình duyệt. Xong thì tải CSV, lưu vào thư mục <code>cleaning/</code>.</div>
<div class="grid" id="grid"></div>
<script>
const DATA = __DATA__, FLAGS = __FLAGS__;
const KEY = "review30vn";
let dec = {}; try { dec = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let cur = FLAGS[0];
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} };
function stat() {
  const v = Object.values(dec);
  document.getElementById("stat").textContent =
    `Loại: ${v.filter(x => x === "drop").length} · Giữ: ${v.filter(x => x === "keep").length} · Tổng cờ: ${DATA.length}`;
}
function tabs() {
  document.getElementById("tabs").innerHTML = FLAGS.map(f => {
    const n = DATA.filter(d => d.flags.includes(f)).length;
    return `<button class="tab ${f === cur ? "on" : ""}" data-f="${f}">${f} (${n})</button>`;
  }).join(" ");
  document.querySelectorAll(".tab").forEach(b => b.onclick = () => { cur = b.dataset.f; render(); });
}
function render() {
  tabs(); stat();
  const g = document.getElementById("grid");
  g.innerHTML = DATA.filter(d => d.flags.includes(cur)).sort((a, b) => a.order[cur] - b.order[cur]).map(d => {
    const s = dec[d.path] || "";
    const src = "../" + d.path.split("/").map(encodeURIComponent).join("/");
    return `<div class="card ${s}" data-p="${d.path}"><img loading="lazy" src="${src}">
      <div class="meta"><b>${d.label}</b> <span class="m">${d.split} / ${d.filename}</span><br>
      <span class="m">${d.info}</span> <a class="open" href="${src}" target="_blank" onclick="event.stopPropagation()">mở</a><br>
      ${s ? `<span class="badge ${s}">${s === "drop" ? "LOẠI" : "GIỮ"}</span>` : ""}</div></div>`;
  }).join("");
  g.querySelectorAll(".card").forEach(c => c.onclick = () => {
    const p = c.dataset.p, s = dec[p];
    if (!s) dec[p] = "drop"; else if (s === "drop") dec[p] = "keep"; else delete dec[p];
    save(); render();
  });
}
document.getElementById("dl").onclick = () => {
  const rows = ["path,decision"].concat(Object.entries(dec).map(([p, d]) => `"${p}",${d}`));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\n")], {type: "text/csv"}));
  a.download = "manual_review.csv"; a.click();
};
render();
</script></body></html>
"""


def main():
    df = read_manifest()
    df["keep"] = df["keep"].astype(str).eq("True")
    todo = df[df["keep"] & (df["split"] != "Test") & df["review_flags"].notna() & (df["review_flags"] != "")]
    order = {f: {} for f in FLAG_ORDER}
    for f, (col, asc) in SORT.items():
        sub = todo[todo["review_flags"].str.contains(f)].sort_values(col, ascending=asc)
        order[f] = {p: k for k, p in enumerate(sub["path"])}
    items = []
    for r in todo.itertuples():
        flags = r.review_flags.split(",")
        info = []
        if "nonfood" in flags:
            info.append(f"non-food {r.clip_p_nonfood:.2f} ({r.clip_top_nonfood})")
        if "mislabel" in flags:
            info.append(f"giống: {r.clip_nearest_other}")
        if "blur" in flags:
            info.append(f"blur {r.lap_var:.0f}")
        if "small" in flags or "wide" in flags:
            info.append(f"{int(r.width)}×{int(r.height)}")
        items.append({"path": r.path, "label": r.label, "split": r.split, "filename": r.filename,
                      "flags": flags, "info": " · ".join(info),
                      "order": {f: order[f].get(r.path, 0) for f in FLAG_ORDER}})
    flags = [f for f in FLAG_ORDER if any(f in i["flags"] for i in items)]
    html = HTML.replace("__DATA__", json.dumps(items, ensure_ascii=False)).replace("__FLAGS__", json.dumps(flags))
    out = CLEANING / "review.html"
    out.write_text(html, encoding="utf-8")
    print(f"{len(items)} ảnh -> {out}")


if __name__ == "__main__":
    main()
