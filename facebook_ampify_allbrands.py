import requests
import time
import pandas as pd
import json
import re
import os

# ===================== KONFIGURATION =====================

APIFY_TOKEN = "apify_api_1aqw8JLwuLhesSRjTCCdhnKmS8m5ar19RNsO"

POSTS_ACTOR_ID = "apify~facebook-posts-scraper"
PAGES_ACTOR_ID = "apify~facebook-pages-scraper"
APIFY_BASE_URL = "https://api.apify.com/v2"

BRANDS = [
    #("Zara", "https://www.facebook.com/Zara"),
    #("H&M Switzerland", "https://www.facebook.com/Hmswitzerland/?brand_redir=361565514249318"),
    #("Mango", "https://www.facebook.com/mango.com"),
    ("Bershka", "https://www.facebook.com/bershka"),

    ("Hugo Boss", "https://www.facebook.com/hugoboss"),
    ("Tommy Hilfiger", "https://www.facebook.com/tommyhilfiger"),
    ("Ted Baker", "https://www.facebook.com/TedBaker"),

    ("Ralph Lauren", "https://www.facebook.com/RalphLauren"),
    ("Miu Miu", "https://www.facebook.com/MiuMiu"),
    ("Armani Exchange", "https://www.facebook.com/armaniexchange"),
    ("Alexander McQueen", "https://www.facebook.com/AlexanderMcQueen"),
    ("Kenzo", "https://www.facebook.com/KENZOParis"),

    ("Prada", "https://www.facebook.com/Prada"),
    ("Louis Vuitton", "https://www.facebook.com/LouisVuitton"),
    ("Gucci", "https://www.facebook.com/GUCCI"),
    ("Saint Laurent", "https://www.facebook.com/ysl"),
]

MAX_POSTS_PER_PAGE = 5000

OUTPUT_DIR = "facebook_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_JSON_ALL = os.path.join(OUTPUT_DIR, "facebook_allbrands_merged.json")

# ===================== HILFSFUNKTION: ACTOR AUSFÜHREN =====================

def run_actor(actor_id: str, actor_input: dict):
    start_url = f"{APIFY_BASE_URL}/acts/{actor_id}/runs"
    resp = requests.post(start_url, params={"token": APIFY_TOKEN}, json=actor_input)
    resp.raise_for_status()

    run = resp.json()["data"]
    run_id = run["id"]
    print(f"Started actor {actor_id}, run ID: {run_id}")

    status = run["status"]
    while status not in ("SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"):
        time.sleep(10)
        run_resp = requests.get(f"{APIFY_BASE_URL}/actor-runs/{run_id}", params={"token": APIFY_TOKEN})
        run_resp.raise_for_status()
        run = run_resp.json()["data"]
        status = run["status"]
        print(f"Run status: {status} ...")

    print(f"Run finished with status: {status}")
    if status != "SUCCEEDED":
        raise RuntimeError(f"Actor {actor_id} finished with status {status}")

    dataset_id = run["defaultDatasetId"]
    items_url = f"{APIFY_BASE_URL}/datasets/{dataset_id}/items"
    items_resp = requests.get(items_url, params={"token": APIFY_TOKEN, "clean": "true", "format": "json"})
    items_resp.raise_for_status()

    items = items_resp.json()
    print(f"Fetched {len(items)} items from dataset {dataset_id}")
    return items

# ===================== MEDIENTYP-KLASSIFIKATION =====================

def classify_media_type(row: pd.Series) -> str:
    """
    Leitet den Medientyp robust aus 'attachments' (oder bei dir evtl. 'media') und 'thumb' ab.
    Rückgabe: 'video', 'carousel', 'single_image' oder 'text_or_link'
    """

    # 1) attachments/media lesen (Apify gibt je nach Actor-Version "attachments" oder "media")
    attachments = None
    if "attachments" in row.index:
        attachments = row["attachments"]
    elif "media" in row.index:
        attachments = row["media"]

    # pd.NA sauber zu None machen
    if attachments is pd.NA or (isinstance(attachments, float) and pd.isna(attachments)):
        attachments = None

    if isinstance(attachments, list) and len(attachments) > 0:
        # Video prüfen
        for att in attachments:
            if not isinstance(att, dict):
                continue
            att_type = att.get("type", "") or ""
            is_video = att.get("isVideo", False) is True
            src = att.get("url") or att.get("src") or att.get("videoUrl") or ""

            if is_video or att_type.lower() == "video" or (isinstance(src, str) and ".mp4" in src):
                return "video"

        # Carousel vs Single
        if len(attachments) > 1:
            return "carousel"
        return "single_image"

    # 2) thumb robust holen (ohne "or" auf pd.NA)
    thumb = row.get("thumb", None)
    if thumb is pd.NA or (isinstance(thumb, float) and pd.isna(thumb)):
        thumb = None

    thumbnail_url = row.get("thumbnailUrl", None)
    if thumbnail_url is pd.NA or (isinstance(thumbnail_url, float) and pd.isna(thumbnail_url)):
        thumbnail_url = None

    # wenn irgendein thumbnail da ist → single_image
    if isinstance(thumb, str) and thumb.strip():
        return "single_image"
    if isinstance(thumbnail_url, str) and thumbnail_url.strip():
        return "single_image"

    return "text_or_link"

# ===================== PIPELINE =====================

def main():
    all_brand_frames = []

    for brand_name, page_url in BRANDS:
        print("\n" + "="*80)
        print(f"BRAND: {brand_name} | {page_url}")
        print("="*80)

        # ---------- POSTS ----------
        posts_input = {
            "startUrls": [{"url": page_url}],
            "resultsLimit": MAX_POSTS_PER_PAGE,
            # wichtig für "ab 01.01.2024"
            "onlyPostsNewerThan": "2023-12-31",
            "proxyConfig": {"useApifyProxy": True},
        }

        print("Running Facebook Posts Scraper...")
        posts_items = run_actor(POSTS_ACTOR_ID, posts_input)
        posts_df = pd.DataFrame(posts_items)

        if posts_df.empty:
            print("No posts returned – skipping brand.")
            continue

        posts_df["time"] = pd.to_datetime(posts_df.get("time"), errors="coerce", utc=True)
        cutoff_date = pd.Timestamp("2024-01-01", tz="UTC")
        posts_df = posts_df[posts_df["time"] >= cutoff_date].copy()

        print("Min time:", posts_df["time"].min())
        print("Max time:", posts_df["time"].max())
        print("Anzahl Posts (>=2024):", len(posts_df))

        # ---------- PAGES ----------
        pages_df = pd.DataFrame()
        try:
            pages_input = {"startUrls": [{"url": page_url}], "proxyConfig": {"useApifyProxy": True}}
            print("Running Facebook Pages Scraper...")
            pages_items = run_actor(PAGES_ACTOR_ID, pages_input)
            pages_df = pd.DataFrame(pages_items)
        except Exception as e:
            print(f"⚠️ Pages Scraper failed for {brand_name} ({page_url}): {e}")
            pages_df = pd.DataFrame([{"pageUrl": page_url, "followers_count": pd.NA, "page_likes": pd.NA}])

        # ---------- Normalisieren ----------
        def pick_first_existing(cols, df, default_name):
            for c in cols:
                if c in df.columns:
                    return c
            df[default_name] = pd.NA
            return default_name

        # Posts mapping (bei dir ist facebookUrl + inputUrl drin)
        page_url_col_posts = pick_first_existing(["pageUrl", "facebookUrl", "inputUrl"], posts_df, "pageUrl")
        time_col = pick_first_existing(["time", "timestamp", "createdTime"], posts_df, "time")
        text_col = pick_first_existing(["text", "postText", "message"], posts_df, "text")
        likes_col = pick_first_existing(["likes", "numberOfLikes"], posts_df, "likes")
        comments_col = pick_first_existing(["comments", "numberOfComments"], posts_df, "comments")
        shares_col = pick_first_existing(["shares", "numberOfShares"], posts_df, "shares")
        post_url_col = pick_first_existing(["url", "postUrl", "topLevelUrl"], posts_df, "url")

        # thumb existiert bei dir evtl nicht, media hat urls
        thumb_col = pick_first_existing(["thumb", "thumbnailUrl", "image"], posts_df, "thumb")

        base_cols = [page_url_col_posts, post_url_col, time_col, text_col, likes_col, comments_col, shares_col, thumb_col]
        if "media" in posts_df.columns:
            base_cols.append("media")
        if "attachments" in posts_df.columns:
            base_cols.append("attachments")
        if "isVideo" in posts_df.columns:
            base_cols.append("isVideo")

        posts_small = posts_df[base_cols].copy()
        posts_small = posts_small.rename(columns={
            page_url_col_posts: "pageUrl",
            post_url_col: "postUrl",
            time_col: "time",
            text_col: "text",
            likes_col: "likes",
            comments_col: "comments",
            shares_col: "shares",
            thumb_col: "thumb"
        })

        posts_small["brand"] = brand_name
        posts_small["media_type"] = posts_small.apply(classify_media_type, axis=1)

        # Pages mapping
        page_url_col_pages = pick_first_existing(["pageUrl", "url", "inputUrl"], pages_df, "pageUrl")
        followers_col = pick_first_existing(["numberOfFollowers", "followers", "followers_count"], pages_df, "followers_count")
        page_likes_col = pick_first_existing(["numberOfLikes", "likes", "page_likes"], pages_df, "page_likes")

        pages_small = pages_df[[page_url_col_pages, followers_col, page_likes_col]].copy()
        pages_small = pages_small.rename(columns={
            page_url_col_pages: "pageUrl",
            followers_col: "followers_count",
            page_likes_col: "page_likes"
        })

        # ---------- Merge ----------
        df = posts_small.merge(pages_small, on="pageUrl", how="left")

        # ---------- Engagement ----------
        for col in ["likes", "comments", "shares"]:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        df["followers_count"] = pd.to_numeric(df["followers_count"], errors="coerce")
        df.loc[df["followers_count"] == 0, "followers_count"] = pd.NA

        df["engagement_raw"] = df["likes"] + df["comments"] + df["shares"]
        df["engagement_per_follower"] = df["engagement_raw"] / df["followers_count"]
        df["engagement_weighted"] = df["likes"] * 1 + df["comments"] * 2 + df["shares"] * 3

        # ---------- Write per brand ----------
        safe_brand = re.sub(r"[^A-Za-z0-9_-]+", "_", brand_name).strip("_")
        out_brand = os.path.join(OUTPUT_DIR, f"facebook_{safe_brand}_merged.json")

        print(f"Writing brand JSON: {out_brand}")
        df.to_json(out_brand, orient="records", force_ascii=False, indent=2)

        all_brand_frames.append(df)

    # ---------- Write all brands ----------
    if all_brand_frames:
        all_df = pd.concat(all_brand_frames, ignore_index=True)
        print(f"\nWriting ALL brands JSON: {OUTPUT_JSON_ALL}")
        all_df.to_json(OUTPUT_JSON_ALL, orient="records", force_ascii=False, indent=2)

    print("Done.")

if __name__ == "__main__":
    main()
