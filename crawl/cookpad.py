"""Cào công thức công khai trên Cookpad VN -> ma trận người dùng x 30 món cho build_data.py --survey.

    python cookpad.py search  [--dish Pho] [--pages 6]   # tải trang tìm kiếm
    python cookpad.py recipes [--limit 20]               # tải trang công thức tìm được
    python cookpad.py build                              # -> out/users.csv, ratings.csv, scenarios.csv
    python cookpad.py test                               # tự kiểm tra, không dùng mạng

rating là ĐỘ MẠNH TƯƠNG TÁC (đăng 1 công thức = 4, từ 2 = 5), không phải số sao người dùng chấm.
"""
import argparse
import csv
import hashlib
import http.client
import json
import random
import re
import secrets
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW, OUT, SALT = HERE / "raw", HERE / "out", HERE / "salt.txt"
DISHES = HERE.parent / "recommend" / "dishes.csv"
SITE = "https://cookpad.com/vn"
DELAY_S = 3
MIN_DISHES = 3  # người có ít món hơn thì không giúp gì cho CF

# cách viết khác (regex) và các món khác bị trùng chữ
PATTERNS = {"Hu tieu": r"hủ (tiếu|tíu)", "Ca kho to": r"cá( \w+){0,3} kho tộ",
            "Mi quang": r"m[ìỳ] qu[ảã]ng", "Banh chung": r"bánh (chưng|trưng)"}
EXCLUDE = {
    "Banh mi": r"bánh mì (hoa cúc|gối|sandwich|ngọt|nướng bơ|hamburger|ngào đường)|pizza|sour ?dough|(vụn|ruột) bánh mì",
    "Pho": r"phở (cuốn|xào|chiên)|(gia vị|bánh) .*phở|phô mai",
    "Canh chua": r"bánh canh",
    "Nem chua": r"nem chua rán",
    "Bun mam": r"bún mắm nêm",  # món miền Trung, khác bún mắm miền Tây
}


def norm(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def load_dishes():
    with open(DISHES, encoding="utf-8-sig", newline="") as f:
        return {r["label"]: norm(r["ten_mon"]) for r in csv.DictReader(f)}


def match(title, dishes):
    """Label món duy nhất có trong tiêu đề (so có dấu); không có hoặc nhiều hơn 1 thì None."""
    t = norm(title)
    hits = [lab for lab, name in dishes.items()
            if re.search(rf"(?<!\w){PATTERNS.get(lab, re.escape(name))}(?!\w)", t)
            and not (lab in EXCLUDE and re.search(EXCLUDE[lab], t))]
    return hits[0] if len(hits) == 1 else None


def parse_recipe(html):
    """(tiêu đề, mã tác giả) lấy từ khối JSON-LD Recipe của chính công thức; None nếu không có."""
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', html, re.S):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        nodes = data if isinstance(data, list) else data.get("@graph", [data])
        for node in nodes:
            if isinstance(node, dict) and node.get("@type") == "Recipe":
                author = node.get("author")
                url = author.get("url") or author.get("@id") or "" if isinstance(author, dict) else ""
                found = re.search(r"/(?:nguoi-su-dung|users)/(\d+)", url)
                if found and node.get("name"):
                    return node["name"], found.group(1)
    return None


NET_ERRORS = (OSError, http.client.HTTPException)  # quá hạn chờ, đứt kết nối, lỗi 5xx


def download(url):
    """Tải 1 trang, lỗi mạng tạm thời thì thử lại tối đa 3 lần. Bị chặn thì dừng hẳn."""
    req = urllib.request.Request(url, headers={"User-Agent": "student-research-crawler", "Accept-Language": "vi"})
    for attempt in range(1, 4):
        time.sleep(DELAY_S * attempt ** 2)  # 3s, 12s, 27s
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                sys.exit(f"Trang từ chối ({e.code}) tại {url}. Dừng lại, không thử cách khác.")
            if e.code == 404:
                return ""
            if attempt == 3:
                raise
        except NET_ERRORS:
            if attempt == 3:
                raise
        print(f"  lỗi mạng, thử lại lần {attempt + 1}: {url}", flush=True)


def fetch(url, path):
    """Trả về HTML, đọc từ raw/ nếu đã tải. Bị chặn thì dừng hẳn."""
    if path.exists():
        return path.read_text(encoding="utf-8")
    html = download(url)
    RAW.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(path)  # bị ngắt giữa chừng không để lại file cụt
    return html


def recipe_ids(html):
    return list(dict.fromkeys(re.findall(r"/cong-thuc/(\d+)", html)))


def cmd_search(a):
    dishes = load_dishes()
    if a.dish and a.dish not in dishes:
        sys.exit(f"--dish phải là 1 trong: {', '.join(dishes)}")
    for label, name in dishes.items():
        if a.dish and label != a.dish:
            continue
        seen = set()
        for page in range(1, a.pages + 1):
            url = f"{SITE}/tim-kiem/{urllib.parse.quote(name)}?page={page}"
            new = set(recipe_ids(fetch(url, RAW / f"search-{label}-{page}.html"))) - seen
            if not new:
                break
            seen |= new
        print(f"{label}: {len(seen)} công thức", flush=True)


def cmd_recipes(a):
    ids = list(dict.fromkeys(i for f in sorted(RAW.glob("search-*.html"))
                             for i in recipe_ids(f.read_text(encoding="utf-8"))))
    random.Random(0).shuffle(ids)  # dừng giữa chừng vẫn có đủ các món
    todo = [i for i in ids if not (RAW / f"recipe-{i}.html").exists()][:a.limit]
    print(f"{len(ids)} công thức, cần tải {len(todo)} (~{len(todo) * (DELAY_S + 1) / 3600:.1f} giờ)")
    fails = 0
    for n, i in enumerate(todo, 1):
        try:
            fetch(f"{SITE}/cong-thuc/{i}", RAW / f"recipe-{i}.html")
            fails = 0
        except NET_ERRORS as e:
            fails += 1
            print(f"  lỗi {i}: {e}")
            if fails >= 5:
                sys.exit("5 lỗi liên tiếp, dừng. Chạy lại sau, phần đã tải được giữ nguyên.")
        if n % 100 == 0:
            print(f"  {n}/{len(todo)}", flush=True)


def write(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def cmd_build(a):
    dishes = load_dishes()
    if not SALT.exists():
        SALT.write_text(secrets.token_hex(16), encoding="ascii")
    salt = SALT.read_text(encoding="ascii")
    pairs, titles, pages, parsed = Counter(), [], 0, 0
    for f in sorted(RAW.glob("recipe-*.html")):
        html = f.read_text(encoding="utf-8")
        if not html:
            continue
        pages += 1
        got = parse_recipe(html)
        if not got:
            continue
        parsed += 1
        title, author = got
        label = match(title, dishes)
        titles.append((title, label or ""))
        if label:
            pairs[hashlib.sha256((salt + author).encode()).hexdigest()[:12], label] += 1
    print(f"trang công thức: {pages}, đọc được tác giả: {parsed}, ghép được món: {sum(pairs.values())}")
    if not pairs:
        sys.exit("Không có dữ liệu. Nếu 'đọc được tác giả' = 0 thì cấu trúc trang khác dự kiến, cần sửa parse_recipe().")
    per_user = Counter(u for u, _ in pairs)
    keep = {u for u, n in per_user.items() if n >= MIN_DISHES}
    per_dish = Counter(d for u, d in pairs if u in keep)

    OUT.mkdir(exist_ok=True)
    write("users.csv", ["user_id", "vung", "an_chay", "di_ung", "ngan_sach"],
          [(u, "", "", "không", "") for u in sorted(keep)])
    write("ratings.csv", ["user_id", "label", "rating"],
          [(u, d, 4 if n == 1 else 5) for (u, d), n in sorted(pairs.items()) if u in keep])
    write("scenarios.csv", ["user_id", "thoi_tiet", "bua", "ngan_sach", "anchor_label", "chon"], [])
    write("check.csv", ["tieu_de", "mon_ghep", "dung_hay_sai"],
          [(*t, "") for t in random.Random(0).sample(titles, min(200, len(titles)))])
    print(f"người dùng: {len(per_user)}, giữ lại (>= {MIN_DISHES} món): {len(keep)}")
    print(f"món có >= 10 người: {sum(n >= 10 for n in per_dish.values())}/30")
    print("Mốc B:", "ĐẠT" if len(keep) >= 100 and sum(n >= 10 for n in per_dish.values()) >= 20 else "CHƯA ĐẠT")


def cmd_test(a):
    d = load_dishes()
    for title, want in [("Bánh căn Phan Rang", "Banh can"), ("Bánh canh cua", "Banh canh"), ("PHỞ BÒ", "Pho"),
                        ("Phở cuốn", None), ("Bánh mì hoa cúc", None), ("Cá lóc kho tộ", "Ca kho to"),
                        ("Hủ tíu Nam Vang", "Hu tieu"), ("Bánh canh chua cay", "Banh canh"),
                        ("Bún riêu và bánh xèo", None), ("Cheesecake phô mai", None),
                        ("Mỳ quảng gà", "Mi quang"), ("Bánh trưng rán", "Banh chung"), ("Bún mắm nêm", None),
                        ("Bún mắm miền Tây", "Bun mam"), ("Pizza bánh mì", None)]:
        assert match(title, d) == want, (title, match(title, d))
    ld = {"@type": "Recipe", "name": "Phở bò", "author": {"url": "https://cookpad.com/vn/nguoi-su-dung/123"}}
    html = f'<a href="/vn/nguoi-su-dung/999">x</a><script type="application/ld+json">{json.dumps(ld)}</script>'
    assert parse_recipe(html) == ("Phở bò", "123")
    assert parse_recipe('<a href="/vn/nguoi-su-dung/999">x</a>') is None
    assert recipe_ids('/vn/cong-thuc/5-pho /vn/cong-thuc/5 /vn/cong-thuc/7') == ["5", "7"]
    # mạng lỗi 2 lần rồi được; bị 403 thì dừng ngay, không thử lại
    real, calls = urllib.request.urlopen, []

    class Page:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def read(self): return b"ok"

    def flaky(*_, **__):
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return Page()

    def blocked(*_, **__):
        calls.append(1)
        raise urllib.error.HTTPError("u", 403, "x", {}, None)

    sleep, time.sleep = time.sleep, lambda s: None
    try:
        urllib.request.urlopen = flaky
        assert download("http://x") == "ok" and len(calls) == 3
        urllib.request.urlopen, calls[:] = blocked, []
        try:
            download("http://x")
        except SystemExit:
            pass
        assert len(calls) == 1
    finally:
        urllib.request.urlopen, time.sleep = real, sleep
    print("OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["search", "recipes", "build", "test"])
    p.add_argument("--dish", help="label món, vd Pho")
    p.add_argument("--pages", type=int, default=6, help="số trang tìm kiếm tối đa mỗi món")
    p.add_argument("--limit", type=int, help="số trang công thức tối đa lần này")
    a = p.parse_args()
    globals()[f"cmd_{a.step}"](a)
