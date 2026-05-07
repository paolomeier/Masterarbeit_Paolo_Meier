import os
import time
import re
import csv
import random
import undetected_chromedriver as uc

import json
from dotenv import load_dotenv

from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver import ChromeOptions

from tiktok_captcha_solver import make_undetected_chromedriver_solver
from selenium_stealth import stealth
from datetime import datetime, timedelta, timezone

import undetected_chromedriver as uc
from selenium.common.exceptions import StaleElementReferenceException

# -------------------------------------------------
# Hashtag / Caption Helper
# -------------------------------------------------

# Alles nach '#' bis zum nächsten Leerzeichen/Zeilenumbruch
HASHTAG_RE = re.compile(r"#([^\s#]+)")



def split_caption_parts(full_caption: str):
    """
    Zerlegt die komplette Caption in:
    - caption_main (ohne 'Keywords:'-Block)
    - hashtags (Liste ohne '#')
    - text_without_hashtags
    - keywords_text (String nach 'Keywords:', falls vorhanden)
    """
    if not full_caption:
        return "", [], "", None

    # Artefakte wie "mehr" / "weniger" am Ende weg
    full_caption = full_caption.replace("mehr", "").replace("weniger", "").strip()

    keywords_text = None
    caption_main = full_caption

    # Keywords-Block abtrennen
    if "Keywords:" in full_caption:
        caption_main, kw_part = full_caption.split("Keywords:", 1)
        keywords_text = kw_part.strip()

    # Hashtags aus caption_main holen (nur der Teil ohne "Keywords")
    hashtags = HASHTAG_RE.findall(caption_main)

    # Text ohne Hashtags
    text_without_hashtags = HASHTAG_RE.sub("", caption_main)
    # Mehrere Leerzeichen aufräumen
    text_without_hashtags = " ".join(text_without_hashtags.split())

    return caption_main.strip(), hashtags, text_without_hashtags.strip(), keywords_text


# -------------------------------------------------
# 1) Konfiguration
# -------------------------------------------------

# (Anzeige-Name, Profil-URL, technischer Name für Dateinamen)
BRANDS_TO_SCRAPE = [
    ("Mango", "https://www.tiktok.com/@mango?lang=en-EN", "mango"),
    ("Prada", "https://www.tiktok.com/@prada?lang=en-EN", "prada"),
]

# Optional: Smartproxy (standardmässig NICHT benutzt)
PROXY_USER = "smart-x5415w9nzlic"
PROXY_PASS = "cXdeyBo2pLMDq3aH"

# Nur Videos ab diesem Datum
START_DATE = datetime(2024, 5, 30, tzinfo=timezone.utc)
END_DATE = datetime(2025, 6, 1, tzinfo=timezone.utc)

# Frisches Profil NUR für den Solver (nicht dein normales Chrome-Profil!)
FRESH_PROFILE_DIR = r"C:\Users\paolo\Project_MA\tiktok_solver_profile"

load_dotenv()
SADCAPTCHA_API_KEY = os.getenv("SADCAPTCHA_API_KEY")

# undetected-chromedriver „safe quit“ Fix (bekannter Bug)
def _safe_del(self):
    try:
        self.quit()
    except OSError:
        pass

uc.Chrome.__del__ = _safe_del


# -------------------------------------------------
# 2) Driver mit SadCaptcha + Stealth
# -------------------------------------------------

import undetected_chromedriver as uc

def create_driver(headless: bool = False, use_proxy: bool = False):
    options = uc.ChromeOptions()

    if headless:
        options.add_argument("--headless=new")

    options.add_argument("--no-sandbox")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")

    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/145.0.0.0 Safari/537.36"
    )

    if use_proxy and PROXY_USER and PROXY_PASS:
        proxy = f"http://{PROXY_USER}:{PROXY_PASS}@proxy.smartproxy.net:3120"
        options.add_argument(f"--proxy-server={proxy}")

    # 🔥 WICHTIG: match auf Chrome Major 145
    driver = uc.Chrome(options=options, version_main=145)

    stealth(
        driver,
        languages=["de-DE", "en-US"],
        vendor="Google Inc.",
        platform="Win32",
        webgl_vendor="Google Inc.",
        renderer="ANGLE (NVIDIA GeForce GTX 1050 Ti Direct3D11 vs_5_0 ps_5_0)",
        fix_hairline=True,
    )
    return driver



# -------------------------------------------------
# 3) Helper-Funktionen
# -------------------------------------------------

def expand_full_caption(driver):
    """
    Macht die komplette Caption sichtbar.

    1) Versucht alte „Mehr“-Buttons (ButtonExpand / StyledButtonBottomLeft)
    2) Falls nicht vorhanden: klickt auf den neuen Pfeil
       mit Klassen wie 'SpanExpandIcon' (siehe Screenshots).
    """
    # 1) alte „Mehr“-Buttons
    try:
        more_buttons = driver.find_elements(
            By.CSS_SELECTOR,
            "button[class*='ButtonExpand'], button[class*='StyledButtonBottomLeft']",
        )
        for btn in more_buttons:
            try:
                if btn.is_displayed():
                    driver.execute_script("arguments[0].click();", btn)
                    time.sleep(1.2)
                    return True
            except Exception:
                continue
    except Exception:
        pass

    # 2) neuer Pfeil (SpanExpandIcon / CustomTDKContainer)
    try:
        arrow_elems = driver.find_elements(
            By.CSS_SELECTOR,
            "span[class*='SpanExpandIcon'], "
            "div[class*='DivCustomTDKContainer'] span[class*='SpanExpandIcon']",
        )
        for el in arrow_elems:
            try:
                if el.is_displayed():
                    driver.execute_script("arguments[0].click();", el)
                    time.sleep(1.2)
                    return True
            except Exception:
                continue
    except Exception:
        pass

    return False


def parse_hashtags(text: str):
    if not text:
        return []
    return re.findall(r"#([A-Za-z0-9_äöüÄÖÜ\-]+)", text)


def parse_count(text: str):
    """ '13.6K' -> 13600 etc."""
    if not text:
        return None
    t = text.upper().replace(",", "").strip()
    if t.endswith("K"):
        return int(float(t[:-1]) * 1_000)
    if t.endswith("M"):
        return int(float(t[:-1]) * 1_000_000)
    if t.endswith("B"):
        return int(float(t[:-1]) * 1_000_000_000)
    try:
        return int(t)
    except Exception:
        return None


def parse_relative_time(text: str):
    """
    Relative Zeit à la 'Vor 6 T.', '7-17' oder '2024-12-27'
    → timezone-aware UTC-Datetime.
    """
    if not text:
        return None

    txt = text.strip()
    now = datetime.now(timezone.utc)

    # 0) Volles Datum: YYYY-MM-DD (z.B. '2024-12-27')
    m = re.match(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})", txt)
    if m:
        year = int(m.group(1))
        month = int(m.group(2))
        day = int(m.group(3))
        try:
            return datetime(year, month, day, tzinfo=timezone.utc)
        except ValueError:
            return None

    # 1) M-D / MM-DD (z.B. '7-17' → aktuelles Jahr, ggf. Jahr - 1)
    m = re.match(r"\s*(\d{1,2})-(\d{1,2})", txt)
    if m:
        month = int(m.group(1))
        day = int(m.group(2))
        year = now.year
        try:
            dt = datetime(year, month, day, tzinfo=timezone.utc)
            # falls Datum in der Zukunft liegt (z.B. 12-31 bei Scrape am 01-02)
            if dt > now:
                dt = datetime(year - 1, month, day, tzinfo=timezone.utc)
            return dt
        except ValueError:
            pass

    # 2) Relative Angaben wie "Vor 6 T.", "Vor 2 Std.", ...
    txt_lower = txt.lower()
    nums = re.findall(r"\d+", txt_lower)
    if not nums:
        return None

    n = int(nums[0])

    if "min" in txt_lower:
        return now - timedelta(minutes=n)
    if "std" in txt_lower:
        return now - timedelta(hours=n)
    if "tg" in txt_lower or "t." in txt_lower or "tag" in txt_lower or "tagen" in txt_lower:
        return now - timedelta(days=n)
    if "woche" in txt_lower or "woch" in txt_lower:
        return now - timedelta(weeks=n)

    return None


def get_caption(driver, wait):
    # 1) warte bis Container da ist (ok)
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, 'div[data-e2e="video-desc"], [data-e2e="v2t-desc"], [data-e2e="v2t-title"]')))

    # 2) expand
    expand_full_caption(driver)

    # 3) jetzt explizit auf NON-EMPTY warten (das ist der Hauptfix!)
    title_txt = safe_text_any(driver, '[data-e2e="v2t-title"]')

    desc_txt = None
    try:
        desc_txt = wait_for_non_empty(driver, wait, '[data-e2e="v2t-desc"]', min_len=2)
    except Exception:
        # Fallback: direkt über die LV-spezifische DivContent-Klasse (wie im Screenshot)
        try:
            desc_txt = wait_for_non_empty(driver, wait, 'div[class*="DivContent"]', min_len=2)
        except Exception:
            desc_txt = safe_text_any(driver, 'div[class*="DivContent"]')

    keywords_txt = safe_text_any(driver, '[data-e2e="v2t-keywords"]')

    parts = [p for p in [title_txt, desc_txt, keywords_txt] if p]
    full_caption = "\n".join(parts).strip()

    # meta fallback wie bei dir (kann bleiben)
    if not full_caption or len(full_caption) < 20:
        try:
            meta = driver.find_element(By.CSS_SELECTOR, "meta[name='description']")
            content = (meta.get_attribute("content") or "").strip()
            if content:
                full_caption = content
        except Exception:
            pass

    return full_caption

def safe_text_any(driver, selector):
    try:
        el = driver.find_element(By.CSS_SELECTOR, selector)
        return _read_text_any(el)
    except Exception:
        return None

def wait_for_non_empty(driver, wait, selector, min_len=1, timeout_msg=""):
    def _cond(d):
        txt = safe_text_any(d, selector)
        return txt if (txt and len(txt) >= min_len) else False
    return wait.until(_cond, timeout_msg)

def expand_full_caption(driver):
    # wie bei dir, aber: scroll into view + click + kurze warte
    candidates = []
    try:
        candidates += driver.find_elements(
            By.CSS_SELECTOR,
            "button[class*='ButtonExpand'], button[class*='StyledButtonBottomLeft'], button:has-text('mehr')"
        )
    except Exception:
        pass

    try:
        # TikTok “mehr” ist oft einfach ein button ohne stabile class; deshalb Text-Fallback:
        candidates += driver.find_elements(By.XPATH, "//button[normalize-space()='mehr' or normalize-space()='More']")
    except Exception:
        pass

    try:
        candidates += driver.find_elements(
            By.CSS_SELECTOR,
            "span[class*='SpanExpandIcon'], div[class*='DivCustomTDKContainer'] span[class*='SpanExpandIcon']"
        )
    except Exception:
        pass

    for el in candidates:
        try:
            if el.is_displayed():
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
                driver.execute_script("arguments[0].click();", el)
                time.sleep(0.6)
                return True
        except Exception:
            continue
    return False




    # 3) Neue LV-Struktur
    title_txt = safe_text('[data-e2e="v2t-title"]')
    desc_txt = safe_text('[data-e2e="v2t-desc"]')
    keywords_txt = safe_text('[data-e2e="v2t-keywords"]')  # enthält "Keywords: ..."

    # 4) Fallback auf alte Selektoren, falls v2t-* mal nicht da ist
    if not desc_txt:
        for sel in (
            'div[data-e2e="browse-video-desc"]',
            'div[data-e2e="video-desc"]',
            'div[data-e2e="search-video-desc"]',
        ):
            try:
                el = wait.until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, sel))
                )
                txt = el.text.strip()
                if txt:
                    desc_txt = txt
                    break
            except TimeoutException:
                continue
            except Exception:
                continue

    # 5) Alles zu einem String zusammensetzen
    parts = []
    if title_txt:
        parts.append(title_txt)
    if desc_txt:
        parts.append(desc_txt)
    if keywords_txt:
        parts.append(keywords_txt)

    full_caption = "\n".join(parts).strip()

    # 6) Fallback: <meta name="description">
    if not full_caption or len(full_caption) < 20:
        try:
            meta = driver.find_element(By.CSS_SELECTOR, "meta[name='description']")
            content = meta.get_attribute("content") or ""

            # Versuch 1: Text innerhalb „...“ oder "...":
            m = re.search(r'[„"](.+?)[”"]', content, flags=re.DOTALL)
            if m:
                full_caption = m.group(1).strip()
            else:
                # Versuch 2: alles nach erstem Doppelpunkt
                if ":" in content:
                    full_caption = content.split(":", 1)[-1].strip()
                else:
                    full_caption = content.strip()
        except Exception:
            pass

    return full_caption




def get_publish_relative(driver):
    """
    Sucht die sichtbare Datums-/Zeitangabe wie
    'Vor 6 T.', 'Vor 5 Std.', '5-27' oder '2024-5-8'.

    Quelle ist u.a. das Div mit der Klasse 'DivMultiLineText'
    (siehe DevTools: hm ✔ · Vor 6 T.).
    """
    selectors = [
        'span[data-e2e="browser-otherInfos"]',
        'span[data-e2e="browser-nickname"]',
        # neuer, stabiler Bereich direkt unter dem Profilnamen:
        'div[class*="DivMultiLineText"] span.TUXText--weight-medium',
        # ganz generischer Fallback
        'span.TUXText--weight-medium',
    ]

    for sel in selectors:
        try:
            elems = driver.find_elements(By.CSS_SELECTOR, sel)
        except Exception:
            continue

        for el in elems:
            txt = el.text.strip()
            if not txt:
                continue

            # Viele Texte sind im Stil 'hm · Vor 6 T.' oder 'hm · 5-27'
            if "·" in txt:
                parts = [p.strip() for p in txt.split("·") if p.strip()]
                if len(parts) >= 2:
                    txt = parts[-1]

            # Nur behalten, wenn es wirklich wie ein Datum/Zeit aussieht
            if (
                "vor" in txt.lower()  # 'Vor 6 T.', 'Vor 5 Std.'
                or re.search(r"\d{1,2}-\d{1,2}", txt)  # '5-27'
                or re.search(r"\d{4}-\d{1,2}-\d{1,2}", txt)  # '2024-5-8'
            ):
                return txt

    return None


def maybe_accept_cookies(driver):
    """Versucht, Cookie/Consent-Banner wegzuklicken, falls vorhanden."""
    try:
        btn = driver.find_element(
            By.XPATH,
            "//button[contains(., 'Alle akzeptieren') or contains(., 'Zustimmen')]",
        )
        btn.click()
        print("🍪 Cookie-Banner akzeptiert.")
        time.sleep(1)
    except Exception:
        pass


def scroll_until_no_new_posts(driver, base_pause=4, max_scrolls=80):
    """
    Soft-Scrollt so lange nach unten, bis TikTok keine neuen Posts mehr nachlädt
    (3x hintereinander gleiche Anzahl) oder max_scrolls erreicht sind.
    """
    last_count = 0
    stable_rounds = 0

    for i in range(max_scrolls):
        driver.execute_script("window.scrollBy(0, 1200);")

        sleep_time = random.uniform(base_pause, base_pause + 4)
        print(f"   ⏳ Warte nach Scroll {i+1}: {sleep_time:.1f}s …")
        time.sleep(sleep_time)

        cards = driver.find_elements(By.CSS_SELECTOR, 'div[data-e2e="user-post-item"]')
        count = len(cards)
        print(f"Scroll {i+1}/{max_scrolls}: {count} Posts im Grid…")

        if count == 0:
            continue

        if count == last_count:
            stable_rounds += 1
        else:
            stable_rounds = 0

        if stable_rounds >= 3:
            print("🔚 Drei Mal hintereinander keine neuen Posts – Stop Scrolling.")
            break

        last_count = count


def extract_timestamp(driver, wait, url_for_log=""):
    """
    Holt das Erstellungsdatum des Videos aus dem JSON:
    __UNIVERSAL_DATA_FOR_REHYDRATION__ → "createTime":"<unixsec>"

    Rückgabe: ISO-String (z.B. '2024-05-21T00:00:00+00:00') oder None.
    """

    try:
        script_el = driver.find_element(By.ID, "__UNIVERSAL_DATA_FOR_REHYDRATION__")
        data_raw = script_el.get_attribute("textContent") or ""

        # Einfacher Regex: erstes Vorkommen von "createTime":"1234567890"
        m = re.search(r'"createTime"\s*:\s*"(\d+)"', data_raw)
        if m:
            ts = int(m.group(1))
            dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            return dt.isoformat()

    except Exception as e:
        print(f"⚠️ Timestamp JSON-Extraction failed for {url_for_log}: {e}")

    # KEIN Fallback mehr auf sichtbare Strings wie 'Vor 5 Std.'
    return None






def extract_views_from_card(card):
    """Versucht, die View-Zahl aus einer Grid-Card zu lesen."""
    for sel in [
        'strong[data-e2e="video-count"]',
        "strong.video-count",
        'strong[class*="VideoCount"]',
    ]:
        try:
            views_el = card.find_element(By.CSS_SELECTOR, sel)
            txt = views_el.text.strip()
            if txt:
                return txt
        except Exception:
            continue
    return None


# -------------------------------------------------
# 4) MAIN
# -------------------------------------------------

if __name__ == "__main__":
    # Gemeinsame CSV für alle Marken
    filename_all = "tiktok_all_brands_2024plus.csv"
    fieldnames = [
        "brand",
        "profile_url",
        "display_name",
        "username",
        "followers",
        "likes_total_profile",
        "video_index",
        "video_url",
        "caption_full",
        "caption_text",
        "hashtags",
        "keywords",
        "likes",
        "comments",
        "saves",
        "views_grid",
        "views_detail",
        "publish_relative",
        "publish_datetime_est",
        "time",
        "scraped_at",
    ]

    # Driver EINMAL erstellen, wie bei dir vorher
    driver = create_driver(headless=False, use_proxy=False)
    wait = WebDriverWait(driver, 20)

    total_videos_scraped_all = 0

    try:
        with open(filename_all, "w", newline="", encoding="utf-8") as f_all:
            writer_all = csv.DictWriter(f_all, fieldnames=fieldnames)
            writer_all.writeheader()

            # Alle Marken nacheinander
            for BRAND, PROFILE_URL, BRAND_ID in BRANDS_TO_SCRAPE:
                print("\n====================================================")
                print(f"🚀 Starte Scraping für: {BRAND}")
                print("📌 URL:", PROFILE_URL)
                print("====================================================\n")

                # Profil laden
                print(f"🔎 Lade Profil: {PROFILE_URL}")
                driver.get(PROFILE_URL)
                time.sleep(5)

                maybe_accept_cookies(driver)

                # Profil-Header abwarten
                wait.until(
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, '[data-e2e="user-title"]')
                    )
                )

                # ---- Profil-Daten ----
                display_name = driver.find_element(
                    By.CSS_SELECTOR, '[data-e2e="user-title"]'
                ).text.strip()

                username = driver.find_element(
                    By.CSS_SELECTOR, '[data-e2e="user-subtitle"]'
                ).text.strip()

                followers_raw = driver.find_element(
                    By.CSS_SELECTOR, 'strong[data-e2e="followers-count"]'
                ).text.strip()

                likes_total_raw = driver.find_element(
                    By.CSS_SELECTOR, 'strong[data-e2e="likes-count"]'
                ).text.strip()

                followers = parse_count(followers_raw)
                likes_total = parse_count(likes_total_raw)

                print("\n👤 Profil:")
                print("  Display Name :", display_name)
                print("  Username     :", username)
                print("  Followers    :", followers_raw, "→", followers)
                print("  Likes total  :", likes_total_raw, "→", likes_total)

                # ---- Grid laden & scrollen ----
                print("\n📽 Sammle Videokarten aus dem Grid…")

                wait.until(
                    EC.presence_of_all_elements_located(
                        (By.CSS_SELECTOR, 'div[data-e2e="user-post-item"]')
                    )
                )
                time.sleep(2)
            
                scroll_until_no_new_posts(driver, base_pause=4, max_scrolls=80)

                grid_cards = driver.find_elements(
                    By.CSS_SELECTOR, 'div[data-e2e="user-post-item"]'
                )
                print(f"  Gefundene Cards im Grid: {len(grid_cards)}")

                posts = []
                for idx, card in enumerate(grid_cards, start=1):
                    views_raw_grid = extract_views_from_card(card)

                    try:
                        link_el = card.find_element(By.CSS_SELECTOR, "a")
                        video_url = link_el.get_attribute("href")
                    except Exception:
                        continue

                    print(f"  Card #{idx}: Views={views_raw_grid}, URL={video_url}")
                    posts.append((idx, video_url, views_raw_grid))

                # -------------------------------------------------
                # CSV pro Marke vorbereiten
                # -------------------------------------------------
                filename_brand = f"tiktok_{BRAND_ID}_2024plus.csv"
                total_videos_scraped_brand = 0

                with open(filename_brand, "w", newline="", encoding="utf-8") as f_brand:
                    writer_brand = csv.DictWriter(f_brand, fieldnames=fieldnames)
                    writer_brand.writeheader()

                    # -------------------------------------------------
                    # Posts nacheinander öffnen und Details scrapen
                    # -------------------------------------------------
                    for video_index, (idx, video_url, views_raw_grid) in enumerate(
                        posts, start=1
                    ):
                        print(f"\n---------------- Video #{video_index} ({BRAND}) ----------------")
                        print("  Grid-Views:", views_raw_grid)
                        print("  Öffne     :", video_url)

                        # Video-Detailseite öffnen
                        driver.get(video_url)
                        time.sleep(4)

                        if len(driver.window_handles) > 1:
                            driver.switch_to.window(driver.window_handles[-1])

                        maybe_accept_cookies(driver)
                        time.sleep(2)

                        current_url = driver.current_url

                        # -------- Caption / Hashtags / Keywords --------
                        try:
                            caption_full = get_caption(driver, wait)
                        except Exception:
                            caption_full = ""

                        (
                            caption_main,
                            hashtags_list,
                            caption_plain,
                            keywords_text,
                        ) = split_caption_parts(caption_full)
                        hashtags_str = ", ".join(hashtags_list)

                        print(f"  Caption   : {caption_plain[:120]}...")
                        print(f"  Hashtags  : {hashtags_list}")
                        print(
                            f"  Keywords  : {keywords_text[:120] if keywords_text else None}"
                        )

                        # -------- Likes / Comments / Saves / Views --------
                        def safe_text_multi(selectors):
                            for sel in selectors:
                                try:
                                    el = driver.find_element(By.CSS_SELECTOR, sel)
                                    txt = el.text.strip()
                                    if txt:
                                        return txt
                                except Exception:
                                    continue
                            return None

                        likes_raw = safe_text_multi(
                            [
                                'strong[data-e2e="browse-like-count"]',
                                'button[data-e2e="browse-like"] strong',
                                'button[data-e2e="like-icon"] strong',
                                'strong[data-e2e="like-count"]',
                                'strong[class*="like-count"]',
                            ]
                        )

                        comments_raw = safe_text_multi(
                            [
                                'strong[data-e2e="browse-comment-count"]',
                                'button[data-e2e="browse-comment"] strong',
                                'strong[data-e2e="comment-count"]',
                                'strong[class*="comment-count"]',
                            ]
                        )

                        saves_raw = safe_text_multi(
                            [
                                'strong[data-e2e="undefined-count"]',
                                'button[data-e2e="browse-favorite"] strong',
                                'strong[class*="favorite-count"]',
                            ]
                        )

                        views_raw_detail = safe_text_multi(
                            [
                                'strong[data-e2e="video-views"]',
                                'strong[data-e2e="browse-view-count"]',
                                'span[data-e2e="view-count"] strong',
                            ]
                        )

                        likes_val = parse_count(likes_raw) if likes_raw else None
                        comments_val = (
                            parse_count(comments_raw) if comments_raw else None
                        )
                        saves_val = parse_count(saves_raw) if saves_raw else None
                        views_detail = (
                            parse_count(views_raw_detail) if views_raw_detail else None
                        )
                        views_grid = (
                            parse_count(views_raw_grid) if views_raw_grid else None
                        )

                        # -------- Zeitangaben --------
                        publish_rel = get_publish_relative(driver)
                        publish_dt = parse_relative_time(publish_rel) if publish_rel else None
                        timestamp_iso = extract_timestamp(driver, wait, url_for_log=video_url)

                        ts_dt = None
                        if timestamp_iso:
                            try:
                                tmp = timestamp_iso
                                if isinstance(tmp, str) and tmp.endswith("Z"):
                                    tmp = tmp.replace("Z", "+00:00")
                                ts_dt = datetime.fromisoformat(tmp)
                            except Exception:
                                ts_dt = None
                        cutoff_dt = publish_dt or ts_dt


                        print("  URL             :", current_url)
                        print(
                            "  Caption         :",
                            caption_plain.replace("\n", " ")[:100]
                            + ("..." if len(caption_plain) > 100 else ""),
                        )
                        print("  Likes           :", likes_raw, "→", likes_val)
                        print("  Comments        :", comments_raw, "→", comments_val)
                        print("  Saves           :", saves_raw, "→", saves_val)
                        print("  ViewsGrid       :", views_raw_grid, "→", views_grid)
                        print("  ViewsDet.       :", views_raw_detail, "→", views_detail)
                        print("  Zeitpunkt(rel)  :", publish_rel, "→", publish_dt)
                        print("  Timestamp(JSON) :", timestamp_iso, "→", ts_dt)
                        print("  → verwendet für Cutoff:", cutoff_dt)

                        # Debug: falls Datum fehlt
                        if cutoff_dt is None:
                            print("⚠️ WARNUNG: Kein Datum gefunden – Video wird übersprungen.")
                            continue

                        # Zu neu -> nicht speichern, aber weiter
                        if cutoff_dt > END_DATE:
                            print(
                                f"⏭ Überspringe: {cutoff_dt.date()} > {END_DATE.date()} (zu neu)."
                            )
                            continue

                        # Zu alt -> abbrechen, weil Profil chronologisch absteigend ist
                        if cutoff_dt < START_DATE:
                            print(
                                f"⛔ STOP: Video vom {cutoff_dt.date()} < {START_DATE.date()} – Schleife beendet."
                            )
                            break
                        # -------- Zeile in CSV schreiben --------
                        row = {
                            "brand": BRAND,
                            "profile_url": PROFILE_URL,
                            "display_name": display_name,
                            "username": username,
                            "followers": followers,
                            "likes_total_profile": likes_total,
                            "video_index": video_index,
                            "video_url": current_url,
                            "caption_full": caption_full,
                            "caption_text": caption_plain,
                            "hashtags": hashtags_str,
                            "keywords": keywords_text,
                            "likes": likes_val,
                            "comments": comments_val,
                            "saves": saves_val,
                            "views_grid": views_grid,
                            "views_detail": views_detail,
                            "publish_relative": publish_rel,
                            "publish_datetime_est": publish_dt.isoformat()
                            if publish_dt
                            else None,
                            "time": timestamp_iso,
                            "scraped_at": datetime.now(timezone.utc).isoformat(),
                        }

                        writer_all.writerow(row)
                        f_all.flush()
                        writer_brand.writerow(row)
                        f_brand.flush()

                        total_videos_scraped_brand += 1
                        total_videos_scraped_all += 1
                        print("💾 Datensatz in CSV geschrieben.")

                        pause = random.uniform(3.0, 6.0)
                        print(f"⏳ kurze Pause: {pause:.1f} Sekunden…")
                        time.sleep(pause)

                print(
                    f"\n✅ Fertig mit Marke: {BRAND} – {total_videos_scraped_brand} Videos gespeichert "
                    f"(in tiktok_{BRAND_ID}_2024plus.csv)."
                )

            print(
                f"\n✅ Gesamt fertig – {total_videos_scraped_all} Videos in 'tiktok_all_brands_2024plus.csv' gespeichert."
            )

    except TimeoutException as e:
        print("⏱ Timeout:", e)
    except WebDriverException as e:
        print("⚠️ WebDriver-Fehler:", e)
    finally:
        driver.quit()
