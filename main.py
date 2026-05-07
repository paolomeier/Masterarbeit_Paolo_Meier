# main.py
import os
import csv
import json
import time
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

# --------------------------------------------------
# Konfiguration
# --------------------------------------------------

load_dotenv()

IG_USER_ID = os.getenv("IG_USER_ID")
ACCESS_TOKEN = os.getenv("LONG_ACCESS_TOKEN")

if not IG_USER_ID or not ACCESS_TOKEN:
    raise RuntimeError("IG_USER_ID oder LONG_ACCESS_TOKEN fehlen in der .env-Datei!")

# Posts ab diesem Datum (inklusive)
SINCE_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)

OUTPUT_CSV = "instagram_posts_2024plus.csv"

BASE_URL = "https://graph.facebook.com/v19.0"

# Pausen
SLEEP_BETWEEN_PAGES = 240      # Sekunden Pause nach jedem Media-Page-Request
SLEEP_BETWEEN_BRANDS = 300     # Sekunden Pause nach jeder Brand (5 Minuten)
RATE_LIMIT_SLEEP = 50 * 60     # 50 Minuten bei (#4) Application request limit

# deine Segmente + Usernames
BRANDS = {
    "Massmarket": [
        ("Zara", "zara"),
        ("H&M", "hm"),
        ("Mango", "mango"),
        ("Bershka", "bershka"),
    ],
    "Premium": [
        ("Hugo Boss", "boss"),
        ("Tommy Hilfiger", "tommyhilfiger"),
        ("Michael Kors", "michaelkors"),
        ("Ted Baker", "tedbaker"),
        ("Polo Ralph Lauren", "poloralphlauren"),
        ("Ralph Lauren", "ralphlauren"),
    ],
    "Accessible Luxury": [
        ("MiuMiu", "miumiu"),
        ("Armani Exchange", "armaniexchange"),
        ("Alexander McQueen", "alexandermcqueen"),
        ("Kenzo", "kenzo"),
    ],
    "Aspirational Luxury": [
        ("Prada", "prada"),
        ("Giorgio Armani", "giorgioarmani"),
        ("Saint Laurent", "ysl"),
        ("Gucci", "gucci"),
        ("Louis Vuitton", "louisvuitton"),
    ],
}


# --------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------

def extract_hashtags(text: str):
    if not text:
        return []
    words = text.split()
    return [w[1:] for w in words if w.startswith("#") and len(w) > 1]


def extract_mentions(text: str):
    if not text:
        return []
    words = text.split()
    return [w[1:] for w in words if w.startswith("@") and len(w) > 1]


def parse_timestamp(ts_str: str):
    """ISO-Zeitstempel von Instagram nach datetime konvertieren."""
    if not ts_str:
        return None
    ts_str = ts_str.replace("Z", "+00:00")
    if ts_str.endswith("+0000"):
        ts_str = ts_str[:-5] + "+00:00"
    try:
        return datetime.fromisoformat(ts_str)
    except ValueError:
        return None


def safe_business_discovery_request(username: str, after_cursor: str | None = None):
    """
    Schickt einen business_discovery-Request mit optionalem 'after'-Cursor.
    Behandelt Rate-Limits (#4) gemäss Doku: warten und erneut versuchen.
    """
    url = f"{BASE_URL}/{IG_USER_ID}"

    # media.limit(100) – Seiten-Größe, 'after' über Cursor
    media_part = "media.limit(100)"
    if after_cursor:
        media_part += f".after({after_cursor})"

    fields = (
        f"business_discovery.username({username})"
        "{followers_count,media_count,"
        f"{media_part}"  # z.B. media.limit(100).after(xxx)
        "{id,caption,timestamp,like_count,comments_count,media_type,media_url,permalink}}"
    )

    params = {
        "fields": fields,
        "access_token": ACCESS_TOKEN,
    }

    while True:
        r = requests.get(url, params=params)
        try:
            data = r.json()
        except Exception:
            data = None

        # Kein JSON / irgendwas sehr kaputt → zurückgeben
        if data is None:
            print("❌ Unerwartete Antwort (kein JSON):", r.status_code, r.text)
            return r

        error = data.get("error")

        # Erfolgreich & kein error → ok
        if r.status_code == 200 and not error:
            return r

        # Rate-Limit (#4) gemäss Doku
        if error:
            code = error.get("code")
            message = error.get("message", "")
            if code == 4 or "(#4) Application request limit reached" in message:
                print("⚠️  Application request limit reached – warte 50 Minuten und versuche erneut …")
                time.sleep(RATE_LIMIT_SLEEP)
                continue  # gleicher Request danach nochmal

        # anderer Fehler → ausgeben und zurückgeben
        print("❌ Fehler bei business_discovery:", r.status_code, json.dumps(data, indent=2, ensure_ascii=False))
        return r


def fetch_media_for_brand(segment: str, brand_name: str, username: str):
    """
    Holt alle Media-Objekte für eine Brand (ab SINCE_DATE) über business_discovery
    mit Cursor-basiertem Paging. Kein next_url-Trick → kein Unsupported-get-Fehler.
    Gibt (brand_followers_count, brand_media_count, media_items) zurück.
    """
    print(f"\n=== {segment} – {brand_name} (@{username}) ===")

    all_media = []
    followers_count = None
    media_count = None

    after_cursor = None
    page_num = 0
    stop_due_to_old_date = False

    while True:
        page_num += 1
        print(f"  → Hole Seite {page_num} für @{username} …")

        r = safe_business_discovery_request(username, after_cursor)
        try:
            data = r.json()
        except Exception:
            print("❌ Konnte JSON nicht parsen, breche für diese Brand ab.")
            break

        # Wenn immer noch ein error drin ist, obwohl es kein Code-4 war → abbrechen
        if "error" in data:
            print("❌ API-Fehler:", json.dumps(data, indent=2, ensure_ascii=False))
            break

        bd = data.get("business_discovery")
        if not bd:
            print("❌ Kein 'business_discovery'-Feld – evtl. Rechteproblem:")
            print(json.dumps(data, indent=2, ensure_ascii=False))
            break

        if followers_count is None:
            followers_count = bd.get("followers_count")
            media_count = bd.get("media_count")
            print(f"Follower: {followers_count}, total media: {media_count}")

        media = bd.get("media", {})
        items = media.get("data", [])

        if not items:
            print("  → Keine weiteren Media-Items erhalten.")
            break

        for m in items:
            ts = parse_timestamp(m.get("timestamp"))
            if not ts:
                continue
            if ts >= SINCE_DATE:
                all_media.append(m)
            else:
                # älter als SINCE_DATE → weitere Seiten bringen nur noch ältere Posts
                stop_due_to_old_date = True
                break

        print(f"  → Bisher gesammelt (>= {SINCE_DATE.date()}): {len(all_media)}")

        if stop_due_to_old_date:
            print("  ⏹ Älter als SINCE_DATE erreicht – beende Pagination für diese Brand.")
            break

        # Cursor-basiertes Paging: 'after' holen
        paging = media.get("paging", {})
        cursors = paging.get("cursors", {})
        after_cursor = cursors.get("after")

        if not after_cursor:
            print("  → Kein 'after'-Cursor mehr – keine weiteren Seiten.")
            break

        print(f"  ⏸ Pause {SLEEP_BETWEEN_PAGES} Sekunden (Rate-Limit-Schutz) …")
        time.sleep(SLEEP_BETWEEN_PAGES)

    print(f"→ Gesammelte Posts ab {SINCE_DATE.date()}: {len(all_media)}")
    return followers_count, media_count, all_media


# --------------------------------------------------
# Hauptprogramm
# --------------------------------------------------

def main():
    fieldnames = [
        "segment",
        "brand",
        "brand_username",
        "brand_followers_count",
        "brand_media_count",
        "post_id",
        "timestamp",
        "caption",
        "caption_length",
        "like_count",
        "comments_count",
        "media_type",
        "permalink",
        "media_url",
        "hashtags",
        "num_hashtags",
        "mentions",
        "num_mentions",
    ]

    total_rows = 0

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for segment, brand_list in BRANDS.items():
            for brand_name, username in brand_list:
                followers, media_count, media_items = fetch_media_for_brand(
                    segment, brand_name, username
                )

                for m in media_items:
                    caption = m.get("caption") or ""
                    hashtags = extract_hashtags(caption)
                    mentions = extract_mentions(caption)

                    row = {
                        "segment": segment,
                        "brand": brand_name,
                        "brand_username": username,
                        "brand_followers_count": followers,
                        "brand_media_count": media_count,
                        "post_id": m.get("id"),
                        "timestamp": m.get("timestamp"),
                        "caption": caption.replace("\n", " ").strip(),
                        "caption_length": len(caption),
                        "like_count": m.get("like_count"),
                        "comments_count": m.get("comments_count"),
                        "media_type": m.get("media_type"),
                        "permalink": m.get("permalink"),
                        "media_url": m.get("media_url"),
                        "hashtags": " ".join(f"#{h}" for h in hashtags),
                        "num_hashtags": len(hashtags),
                        "mentions": " ".join(f"@{u}" for u in mentions),
                        "num_mentions": len(mentions),
                    }
                    writer.writerow(row)
                    total_rows += 1

                print(f"✅ {len(media_items)} Posts geschrieben für @{username}")
                print(f"⏸ Warte {SLEEP_BETWEEN_BRANDS} Sekunden vor der nächsten Brand …")
                time.sleep(SLEEP_BETWEEN_BRANDS)

    print(f"\n✅ Fertig! Insgesamt {total_rows} Posts gespeichert in: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
