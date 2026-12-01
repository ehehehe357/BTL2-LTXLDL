"""Tải 4 mốc Inside Airbnb của thành phố trong config, rồi lọc theo ID của nhóm (nếu là Prague)."""
import argparse
from pathlib import Path

import pandas as pd
import requests
import yaml

BASE = "https://data.insideairbnb.com"
FILES = ["listings.csv.gz", "calendar.csv.gz", "reviews.csv.gz"]
IDS = Path("samples")                                                 # Thư mục chứa các file ID mẫu của nhóm


# Hàm tải tệp từ Inside Airbnb và lưu vào đĩa
def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:                     # Nếu file đã tải đầy đủ thì bỏ qua
        print("  đã có:", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)                    # Tạo thư mục chứa file nếu chưa có
    print("  tải:", url)
    tmp = dest.with_suffix(dest.suffix + ".part")                     # Tải vào file tạm .part để tránh lỗi file dở dang
    with requests.get(url, stream=True, timeout=120,
                      headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()                                          # Báo lỗi nếu HTTP request thất bại
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):                     # Đọc từng khối 1MB
                f.write(chunk)
    tmp.rename(dest)                                                  # Đổi tên file tạm thành file chính thức sau khi tải xong


# Lọc bảng listings theo danh sách listing_id của nhóm
def filter_listings(path, ids):
    df = pd.read_csv(path, low_memory=False)                          # Đọc toàn bộ bảng listings thô
    df = df[df["id"].isin(ids["listing_id"])]                         # Chỉ giữ lại các listing thuộc danh sách của nhóm
    return df.merge(ids.rename(columns={"listing_id": "id"}), on="id", how="left")  # Ghép thêm thông tin phân vùng


# Lọc bảng calendar theo danh sách listing_id của nhóm (đọc theo chunk để tiết kiệm RAM)
def filter_calendar(path, listing_ids):
    parts = []                                                        # Danh sách gom các phần dữ liệu đã lọc
    for chunk in pd.read_csv(path, usecols=["listing_id", "date", "available"],
                             chunksize=500_000):                      # Đọc từng khối 500.000 dòng
        parts.append(chunk[chunk["listing_id"].isin(listing_ids)])   # Chỉ giữ dòng có listing_id trong danh sách
    return pd.concat(parts, ignore_index=True)                        # Nối lại thành một DataFrame duy nhất


# Lọc bảng reviews theo danh sách review_id của nhóm
def filter_reviews(path, rev):
    df = pd.read_csv(path, low_memory=False)                          # Đọc bảng reviews thô
    df = df[df["id"].isin(rev["review_id"])]                          # Chỉ giữ lại các review thuộc danh sách mẫu
    flags = rev.rename(columns={"review_id": "id"})[["id", "llm_sample", "hand_label"]]  # Lấy cờ mẫu llm và nhãn tay
    return df.merge(flags, on="id", how="left")                       # Ghép cờ mẫu vào bảng review


# Kiểm tra nhanh tính toàn vẹn của dữ liệu sau khi lọc (an toàn, không crash khi đổi thành phố)
def check(l, c, r, is_last):
    print(f"  dòng: listings={len(l)}, calendar={len(c)}, reviews={len(r)}")
    if not l.empty and "room_type" in l.columns:                      # Kiểm tra phân bố loại phòng nếu có cột
        print("  room_type:", l["room_type"].value_counts().to_dict())
    if not l.empty and "number_of_reviews" in l.columns:              # Đếm số căn chưa có review
        print("  số listing number_of_reviews=0:", int((l["number_of_reviews"] == 0).sum()))
    if is_last and not l.empty and "price" in l.columns:              # Kiểm tra số căn thiếu giá ở mốc cuối
        print("  số listing thiếu price (mốc cuối):", int(l["price"].isna().sum()))
    if not l.empty and "analysis_area" in l.columns:                  # Kiểm tra số căn mỗi phân vùng A01-A08
        print("  số listing mỗi vùng:", l["analysis_area"].value_counts().sort_index().to_dict())


# Hàm điều phối chính: Tải và xử lý dữ liệu theo cấu hình YAML
def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)                                       # Đọc cấu hình từ file YAML

    paths = cfg.get("paths", {})                                      # Đọc nhóm cấu hình đường dẫn
    raw_dir = Path(paths.get("raw_dir", "data/raw"))                  # Thư mục lưu dữ liệu thô (mặc định data/raw)
    out_dir = Path(paths.get("processed_dir", "data/processed"))      # Thư mục lưu dữ liệu đã lọc (data/processed)
    out_dir.mkdir(parents=True, exist_ok=True)                        # Tạo thư mục output nếu chưa tồn tại

    # Chỉ lọc theo file ID nếu là Prague và file ID mẫu thực tế tồn tại
    lid_path = IDS / "listing_ids.csv"
    rid_path = IDS / "review_ids.csv"
    use_filter = (cfg.get("city", "").lower() == "prague") and lid_path.exists() and rid_path.exists()  # Điều kiện lọc ID
    lid = pd.read_csv(lid_path) if use_filter else None               # Đọc danh sách listing_id nếu bật lọc
    rid = pd.read_csv(rid_path) if use_filter else None               # Đọc danh sách review_id nếu bật lọc

    snaps = [str(s) for s in cfg["snapshots"]]                        # Danh sách các mốc chụp
    for i, snap in enumerate(snaps):                                  # Duyệt qua từng mốc chụp
        print(f"== Mốc {snap}")
        for name in FILES:                                            # Tải lần lượt 3 file: listings, calendar, reviews
            url = f"{BASE}/{cfg['data_root']}/{snap}/data/{name}"
            download(url, raw_dir / snap / name)                      # Tải file vào thư mục raw

        if use_filter:                                                # Nếu là Prague: lọc theo đúng danh sách ID mẫu
            l = filter_listings(raw_dir / snap / "listings.csv.gz", lid)
            c = filter_calendar(raw_dir / snap / "calendar.csv.gz", set(lid["listing_id"]))
            r = filter_reviews(raw_dir / snap / "reviews.csv.gz", rid)
        else:                                                         # Nếu là thành phố khác: giữ nguyên dữ liệu đã tải
            l = pd.read_csv(raw_dir / snap / "listings.csv.gz", low_memory=False)
            c = pd.read_csv(raw_dir / snap / "calendar.csv.gz", usecols=["listing_id", "date", "available"], low_memory=False)
            r = pd.read_csv(raw_dir / snap / "reviews.csv.gz", low_memory=False)

        check(l, c, r, is_last=(i == len(snaps) - 1))                 # Kiểm tra chất lượng dữ liệu mốc hiện tại
        l.to_csv(out_dir / f"listings_{snap}.csv.gz", index=False)    # Xuất file listings đã lọc ra thư mục processed
        c.to_csv(out_dir / f"calendar_{snap}.csv.gz", index=False)    # Xuất file calendar đã lọc ra thư mục processed
        r.to_csv(out_dir / f"reviews_{snap}.csv.gz", index=False)     # Xuất file reviews đã lọc ra thư mục processed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    main(ap.parse_args().config)
