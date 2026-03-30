from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# =========================================================
# 0) CONFIG
# =========================================================

@dataclass
class PrepConfig:
    instagram_csv: Path
    facebook_dir: Path
    tiktok_dir: Path

    facebook_pages_dir: Optional[Path] = None
    repaired_dir: Path = Path("repaired_raw")

    out_master_csv: Path = Path("prepared_master_dataset.csv")
    out_master_xlsx: Optional[Path] = None

    timezone: str = "Europe/Zurich"
    date_dayfirst: bool = True

    csv_sep: str = ","
    csv_encoding: str = "utf-8"
    out_csv_sep: str = ";"

    analysis_start: str = "2024-06-01"
    analysis_end: str = "2025-05-30"


# =========================================================
# 1) TARGET SCHEMA
# =========================================================

FINAL_COLS = [
    "segment",
    "platform",
    "brand",
    "post_id",
    "timestamp_excel",
    "month",
    "weekday",
    "time",
    "caption",
    "caption_length",
    "num_hashtags",
    "has_hashtag",
    "has_url",
    "mentions",
    "num_mentions",
    "has_emoji",
    "num_emojis",
    "media_type",
    "vertical_fashion",
    "vertical_beauty",
    "vertical_jewelry_watches",
    "vertical_accessories",
    "vertical_home",
    "content_product_promo",
    "content_lifestyle_experience",
    "content_brand_identity_heritage",
    "content_exclusivity_scarcity",
    "content_event_runway",
    "content_collaboration",
    "content_community_interaction",
    "content_sustainability_responsibility",
    "content_primary",
    "is_crosspost",
    "engagement_rate_all",
    "engagement_rate_platform_specific",
    "likes",
    "comments",
    "shares",
    "saves",
    "views",
    "followers",
    "media_url",
]


# =========================================================
# 1A) BRAND RULES
# =========================================================

BRAND_CANONICAL_MAP = {
    "zara": "Zara",
    "zara.com": "Zara",
    "h&m": "H&M",
    "hm": "H&M",
    "h & m": "H&M",
    "bershka": "Bershka",
    "mango": "Mango",
    "gucci": "Gucci",
    "prada": "Prada",
    "lvmh": "Louis Vuitton",
    "louis vuitton": "Louis Vuitton",
    "louis vuittion": "Louis Vuitton",
    "boss": "Hugo Boss",
    "hugo boss": "Hugo Boss",
    "ralph lauren": "Polo Ralph Lauren",
    "polo ralph lauren": "Polo Ralph Lauren",
    "tommy hilfiger": "Tommy Hilfiger",
    "ted baker": "Ted Baker",
    "saint laurent": "Saint Laurent",
    "saint-laurent": "Saint Laurent",
    "ysl": "Saint Laurent",
}

EXCLUDED_BRANDS = {
    "armani exchange",
    "alexander mcqueen",
    "kenzo",
    "miumiu",
    "miu miu",
    "giorgio armani",
}

SEGMENT_MAP = {
    "Prada": "Luxus",
    "Gucci": "Luxus",
    "Louis Vuitton": "Luxus",
    "Saint Laurent": "Luxus",
    "Hugo Boss": "Premium",
    "Tommy Hilfiger": "Premium",
    "Ted Baker": "Premium",
    "Polo Ralph Lauren": "Premium",
    "Mango": "Massenmarkt",
    "Zara": "Massenmarkt",
    "H&M": "Massenmarkt",
    "Bershka": "Massenmarkt",
}


def normalize_brand_name(x: str) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return ""

    s = s.replace("\u00a0", " ").replace("\ufeff", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+m\.\s*s\.?\s*$", "", s, flags=re.IGNORECASE).strip()

    key = re.sub(r"\s+", " ", s.lower()).strip()
    return BRAND_CANONICAL_MAP.get(key, s)


def is_excluded_brand(x: str) -> bool:
    if x is None:
        return False
    key = re.sub(r"\s+", " ", str(x).strip().lower())
    return key in EXCLUDED_BRANDS


# =========================================================
# 2) UTILITIES
# =========================================================

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HASHTAG_RE = re.compile(r"(?<!\w)#([A-Za-z0-9_]+)", re.UNICODE)
_MENTION_RE = re.compile(r"(?<!\w)@([A-Za-z0-9_.]+)", re.UNICODE)
_ISO_HINT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T", re.IGNORECASE)
_ILLEGAL_EXCEL_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_MEDIA_ANYCOL_RE = re.compile(r"^media[./](\d+)[./]", re.IGNORECASE)

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "\U0001F1E6-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)


def ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_folder_files(folder: Path, pattern: str) -> List[Path]:
    return sorted(folder.glob(pattern))


def col_or_default(df: pd.DataFrame, col: str, default) -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series([default] * len(df), index=df.index)


def pick_first_existing_ci(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = {str(c).strip().lower(): str(c).strip() for c in df.columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in cols:
            return cols[key]
    return None


def to_numeric(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype="float64")
    s = series.astype(str).str.replace(",", "", regex=False).str.strip()
    s = s.where(~s.isin(["nan", "None", ""]), np.nan)
    return pd.to_numeric(s, errors="coerce")


def parse_timestamp(series: pd.Series, cfg: PrepConfig) -> pd.Series:
    s = series.copy()
    numeric = pd.to_numeric(s, errors="coerce")
    numeric_ratio = float(numeric.notna().mean()) if len(numeric) else 0.0

    if numeric_ratio > 0.7:
        med = numeric.dropna().astype(float).median()
        dt = pd.to_datetime(
            numeric,
            unit="ms" if med > 1e12 else "s",
            utc=True,
            errors="coerce",
        )
    else:
        s_str = s.astype(str).str.strip()
        looks_iso_ratio = (
            s_str.fillna("").astype(str).str.match(_ISO_HINT_RE).mean()
            if len(s_str)
            else 0.0
        )
        if looks_iso_ratio > 0.5:
            dt = pd.to_datetime(s, errors="coerce", dayfirst=False, utc=True)
        else:
            dt = pd.to_datetime(
                s,
                errors="coerce",
                dayfirst=cfg.date_dayfirst,
                utc=True,
            )

    try:
        dt = dt.dt.tz_convert(cfg.timezone)
    except Exception:
        pass
    return dt


def normalize_id_string(x) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none", ""}:
        return ""
    if "e+" in s.lower() or "e-" in s.lower():
        try:
            d = Decimal(s)
            if d == d.to_integral_value():
                return str(d.to_integral_value())
            return format(d, "f").rstrip("0").rstrip(".")
        except Exception:
            return s
    if re.fullmatch(r"\d+\.0", s):
        return s[:-2]
    return s


def normalize_url(u: str) -> str:
    if u is None:
        return ""
    s = str(u).strip().lower()
    s = s.replace("m.facebook.com/", "www.facebook.com/")
    return s.rstrip("/")


def make_csv_safe_text(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str)
    s = s.str.replace("\r\n", "\n", regex=False)
    s = s.str.replace("\r", "\n", regex=False)
    s = s.str.replace("\n", " ", regex=False)
    s = s.str.replace("\t", " ", regex=False)
    s = s.str.replace(_ILLEGAL_EXCEL_RE, "", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


make_excel_safe_text = make_csv_safe_text


def normalize_media_type_instagram(mt: str) -> str:
    x = ("" if mt is None else str(mt)).strip().upper()
    if x == "IMAGE":
        return "image"
    if x == "VIDEO":
        return "video"
    if x == "CAROUSEL_ALBUM":
        return "carousel"
    return "other"


def sniff_csv_sep(path: Path, encoding: str = "utf-8") -> str:
    sample = ""
    with path.open("r", encoding=encoding, errors="replace", newline="") as f:
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            sample += line
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t"])
        return dialect.delimiter
    except Exception:
        return ","


def repair_instagram_caption_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    t = str(text)
    t = t.replace("�", "'")
    t = re.sub(r"\s+", " ", t).strip()
    return t


# =========================================================
# 2B) TIKTOK CAPTION CLEANUP
# =========================================================

_TT_PREFIX_FULL_RE = re.compile(
    r"""^\s*
    [\d\.,KkMm]+\s*Likes?\s*,?\s*
    [\d\.,KkMm]+\s*(?:Kommentare|Comments?)\.?
    \s*T(?:ik)?Tok[- ]?Video\s+(?:von|from)\s+.*?:\s*
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

_TT_VIDEO_MARKER_RE = re.compile(
    r"T(?:ik)?Tok[- ]?Video\s+(?:von|from)\s+.*?:\s*",
    flags=re.IGNORECASE,
)

_TT_LEADING_METRICS_RE = re.compile(
    r"""^\s*
    [\d\.,KkMm]+\s*Likes?\s*,?\s*
    [\d\.,KkMm]+\s*(?:Kommentare|Comments?)\.?
    \s*
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

_TIKTOK_URL_RE = re.compile(r"^https?://(www\.)?tiktok\.com/", re.IGNORECASE)


def clean_tiktok_caption(text: str) -> str:
    if not isinstance(text, str):
        return ""

    t = str(text)
    t = t.replace("\ufeff", "").replace("\u00A0", " ").replace("\u200b", "")
    t = t.replace("„", '"').replace("“", '"').replace("”", '"').strip()

    t = _TT_PREFIX_FULL_RE.sub("", t)
    t = _TT_VIDEO_MARKER_RE.sub("", t)
    t = _TT_LEADING_METRICS_RE.sub("", t)

    t = t.strip().lstrip('"').rstrip('"').strip()
    t = re.sub(r"\s+", " ", t).strip()
    return t


# =========================================================
# 2C) FACEBOOK MEDIA TYPE INFERENCE
# =========================================================

def _parse_media_list_cell(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, list):
        return [x for x in v if isinstance(x, dict)]
    if isinstance(v, dict):
        return [v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("[") or s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
                if isinstance(obj, dict):
                    return [obj]
            except Exception:
                return []
    return []


def infer_facebook_media_type(raw: pd.DataFrame) -> pd.Series:
    n = len(raw)
    idx = raw.index

    is_video = raw.get("isVideo", pd.Series([False] * n, index=idx))
    is_video = (
        is_video.fillna(False)
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    out = pd.Series(["other"] * n, index=idx, dtype="object")

    if "media" in raw.columns:
        media_lists = raw["media"].apply(_parse_media_list_cell)
        media_count = media_lists.apply(len).astype(int)

        def _has_typename(lst, name: str) -> bool:
            name = name.lower()
            for d in lst:
                if str(d.get("__typename", "")).strip().lower() == name:
                    return True
            return False

        any_video_tn = media_lists.apply(lambda lst: _has_typename(lst, "video"))
        any_photo_tn = media_lists.apply(lambda lst: _has_typename(lst, "photo"))

        out[is_video | any_video_tn] = "video"
        not_video = out.ne("video")
        out[not_video & (media_count >= 2)] = "carousel"

        remaining = out.eq("other") & not_video
        out[remaining & (media_count == 1) & any_photo_tn] = "image"
        out[remaining & (media_count == 1) & (~any_photo_tn)] = "image"
        return out

    by_i: dict[int, list[str]] = {}
    for c in raw.columns:
        m = _MEDIA_ANYCOL_RE.match(str(c).strip())
        if m:
            by_i.setdefault(int(m.group(1)), []).append(str(c).strip())

    typename_cols = []
    for _, cols in by_i.items():
        for c in cols:
            if c.lower().endswith("__typename"):
                typename_cols.append(c)

    if typename_cols:
        tn = raw[typename_cols].fillna("").astype(str).str.strip().str.lower()
        any_video_tn = tn.eq("video").any(axis=1)
        any_photo_tn = tn.eq("photo").any(axis=1)
    else:
        any_video_tn = pd.Series([False] * n, index=idx)
        any_photo_tn = pd.Series([False] * n, index=idx)

    media_item_count = pd.Series([0] * n, index=idx, dtype="int64")
    for _, cols in by_i.items():
        block = raw[cols].copy()
        s = block.fillna("").astype(str).apply(lambda col: col.str.strip())
        present = (~s.isin(["", "nan", "none", "None"])).any(axis=1)
        media_item_count = media_item_count + present.astype(int)

    out[is_video | any_video_tn] = "video"
    not_video = out.ne("video")
    out[not_video & (media_item_count >= 2)] = "carousel"

    remaining = out.eq("other") & not_video
    out[remaining & (media_item_count == 1) & any_photo_tn] = "image"
    out[remaining & (media_item_count == 1) & (~any_photo_tn)] = "image"

    return out


# =========================================================
# 2D) REPAIR INPUTS
# =========================================================

def repair_csv_by_column_count(
    in_path: Path,
    out_path: Path,
    badlog_path: Path,
    sep: str = ",",
    encoding: str = "utf-8",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    badlog_path.parent.mkdir(parents=True, exist_ok=True)

    dialect = csv.excel
    dialect.delimiter = sep

    encodings_to_try = [encoding, "utf-8-sig", "cp1252", "latin1"]
    used_encoding = None
    last_error = None

    for enc in encodings_to_try:
        try:
            with in_path.open("r", encoding=enc, newline="") as f:
                header_line = f.readline()
                if not header_line:
                    raise ValueError(f"Empty file: {in_path}")
            used_encoding = enc
            print(f"[REPAIR IG] using encoding: {used_encoding}")
            break
        except UnicodeDecodeError as e:
            last_error = e

    if used_encoding is None:
        raise last_error

    with in_path.open(
        "r",
        encoding=used_encoding,
        newline="",
        errors="replace",
    ) as f:
        header_line = f.readline()
        header = next(csv.reader([header_line], dialect=dialect))
        ncols = len(header)

        with (
            out_path.open("w", encoding="utf-8", newline="") as out_f,
            badlog_path.open("w", encoding="utf-8", newline="") as bad_f,
        ):
            writer = csv.writer(
                out_f,
                quoting=csv.QUOTE_ALL,
                escapechar="\\",
                lineterminator="\n",
                delimiter=sep,
            )
            bad_writer = csv.writer(
                bad_f,
                quoting=csv.QUOTE_ALL,
                escapechar="\\",
                lineterminator="\n",
            )

            writer.writerow(header)
            bad_writer.writerow(["reason", "raw_accumulator"])

            accumulator = ""
            line_no = 1

            for line in f:
                line_no += 1
                accumulator += line

                try:
                    rows = list(csv.reader([accumulator], dialect=dialect))
                except csv.Error:
                    continue

                if not rows:
                    accumulator = ""
                    continue

                row = rows[0]

                if len(row) < ncols:
                    continue

                if len(row) == ncols:
                    writer.writerow(row)
                else:
                    bad_writer.writerow([f"too_many_columns@line{line_no}", accumulator])

                accumulator = ""

            if accumulator.strip():
                bad_writer.writerow(["leftover_at_eof", accumulator])

    print(f"[REPAIR IG] wrote: {out_path}")
    print(f"[REPAIR IG] bad rows log: {badlog_path}")


def _strip_bom(text: str) -> str:
    return text.lstrip("\ufeff")


def _extract_json_array(text: str) -> str:
    t = text.strip()
    lb = t.find("[")
    rb = t.rfind("]")
    if lb != -1 and rb != -1 and rb > lb:
        return t[lb : rb + 1]
    return t


def repair_facebook_json_file(
    in_path: Path,
    out_path: Path,
    badlog_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    badlog_path.parent.mkdir(parents=True, exist_ok=True)

    raw_text = in_path.read_text(encoding="utf-8", errors="replace")
    raw_text = _strip_bom(raw_text)
    candidate = _extract_json_array(raw_text)

    try:
        raw = json.loads(candidate)
    except Exception as e:
        badlog_path.write_text(
            f"FAILED JSON PARSE: {in_path}\n{e}\n",
            encoding="utf-8",
        )
        print(f"[REPAIR FB] FAILED parse: {in_path.name} -> logged: {badlog_path}")
        return

    if isinstance(raw, dict) and "items" in raw and isinstance(raw["items"], list):
        out_obj = {"items": raw["items"]}
    elif isinstance(raw, list):
        out_obj = {"items": raw}
    elif isinstance(raw, dict):
        out_obj = {"items": [raw]}
    else:
        out_obj = {"items": []}

    out_path.write_text(
        json.dumps(out_obj, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[REPAIR FB] wrote: {out_path.name}")


def repair_facebook_dir(cfg: PrepConfig) -> Path:
    in_dir = cfg.facebook_dir
    out_dir = cfg.repaired_dir / "Facebook_Data_clean"
    bad_dir = cfg.repaired_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)

    files = load_folder_files(in_dir, "*.json")
    if not files:
        raise FileNotFoundError(f"No JSON files found in Facebook folder: {in_dir}")

    for p in files:
        out_path = out_dir / p.name
        badlog = bad_dir / f"{p.stem}__badjson.log"
        repair_facebook_json_file(p, out_path, badlog)

    return out_dir


# =========================================================
# 3) READERS
# =========================================================

def read_csv_file(path: Path, cfg: PrepConfig) -> pd.DataFrame:
    try:
        df = pd.read_csv(
            path,
            engine="python",
            sep=cfg.csv_sep,
            encoding=cfg.csv_encoding,
            dtype=str,
            on_bad_lines="skip",
        )
    except Exception:
        df = pd.DataFrame()

    if df.shape[1] <= 1:
        for alt in [";", ",", "\t"]:
            if alt == cfg.csv_sep:
                continue
            try:
                df2 = pd.read_csv(
                    path,
                    engine="python",
                    sep=alt,
                    encoding=cfg.csv_encoding,
                    dtype=str,
                    on_bad_lines="skip",
                )
                if df2.shape[1] > df.shape[1]:
                    print(f"[CSV] Detected delimiter '{alt}' for {path.name}")
                    df = df2
                    break
            except Exception:
                continue

    df.columns = [str(c).strip() for c in df.columns]
    return df


def read_facebook_json_file(path: Path) -> pd.DataFrame:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "items" in raw and isinstance(raw["items"], list):
        items = raw["items"]
    elif isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = [raw]
    else:
        items = []

    df = pd.json_normalize(items, sep=".")
    df.columns = [str(c).strip() for c in df.columns]
    return df


# =========================================================
# 4) FACEBOOK PAGE LIKES
# =========================================================

def load_facebook_page_likes(cfg: PrepConfig) -> Dict[str, float]:
    if not cfg.facebook_pages_dir:
        return {}

    files = sorted(Path(cfg.facebook_pages_dir).glob("*.json"))
    if not files:
        return {}

    mapping: Dict[str, float] = {}
    for p in files:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

        item = (
            raw[0]
            if isinstance(raw, list) and raw
            else raw if isinstance(raw, dict) else None
        )
        if not isinstance(item, dict):
            continue

        page_url = normalize_url(item.get("pageUrl", ""))
        likes = item.get("likes", None)
        if page_url and likes is not None:
            try:
                mapping[page_url] = float(likes)
            except Exception:
                pass

    return mapping


# =========================================================
# 5) PLATFORM LOADERS
# =========================================================

def _apply_brand_rules(df: pd.DataFrame) -> pd.DataFrame:
    if "brand" not in df.columns:
        return df
    df = df.copy()
    df["brand"] = df["brand"].astype(str).map(normalize_brand_name)
    df = df[~df["brand"].map(is_excluded_brand)].copy()
    return df


def load_instagram(cfg: PrepConfig) -> pd.DataFrame:
    out_dir = cfg.repaired_dir / "Instagram_clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = cfg.repaired_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    cleaned = out_dir / f"{cfg.instagram_csv.stem}__clean.csv"
    badlog = log_dir / f"{cfg.instagram_csv.stem}__badrows.csv"

    ig_sep = sniff_csv_sep(cfg.instagram_csv, cfg.csv_encoding)
    print(f"[IG] detected delimiter: '{ig_sep}'")

    repair_csv_by_column_count(
        in_path=cfg.instagram_csv,
        out_path=cleaned,
        badlog_path=badlog,
        sep=ig_sep,
        encoding=cfg.csv_encoding,
    )

    raw = pd.read_csv(
        cleaned,
        engine="python",
        sep=ig_sep,
        encoding="utf-8",
        dtype=str,
        on_bad_lines="skip",
    )
    raw.columns = [str(c).strip() for c in raw.columns]

    post_col = pick_first_existing_ci(raw, ["permalink", "post_id", "id"])
    ts_col = pick_first_existing_ci(raw, ["timestamp", "time", "created_time", "created_at"])
    cap_col = pick_first_existing_ci(raw, ["caption", "text", "message"])
    brand_col = pick_first_existing_ci(raw, ["brand", "brand_name", "username", "brand_username"])
    mt_col = pick_first_existing_ci(raw, ["media_type", "type"])
    murl_col = pick_first_existing_ci(raw, ["media_url", "url", "thumbnail_url"])

    df = pd.DataFrame(index=raw.index)
    df["platform"] = "Instagram"
    df["post_id"] = col_or_default(raw, post_col or "___missing___", "").astype(str).apply(normalize_id_string)
    df["brand"] = col_or_default(raw, brand_col or "brand", "").astype(str)
    df["timestamp"] = parse_timestamp(col_or_default(raw, ts_col or "___missing___", np.nan), cfg)
    df["caption"] = col_or_default(raw, cap_col or "caption", "").astype(str).map(repair_instagram_caption_text)
    df["media_type"] = col_or_default(raw, mt_col or "media_type", "").astype(str).map(normalize_media_type_instagram)
    df["media_url"] = col_or_default(raw, murl_col or "media_url", "").astype(str)

    df["likes"] = to_numeric(col_or_default(raw, "like_count", 0)).fillna(0)
    df["comments"] = to_numeric(col_or_default(raw, "comments_count", 0)).fillna(0)
    df["shares"] = 0.0
    df["saves"] = 0.0
    df["views"] = np.nan
    df["followers"] = to_numeric(col_or_default(raw, "brand_followers_count", np.nan))

    for c in ["platform", "post_id", "brand", "caption", "media_type", "media_url"]:
        df[c] = make_excel_safe_text(df[c])

    df["post_id"] = df["post_id"].fillna("").astype(str).str.strip()
    df = df[df["post_id"].str.len() > 0].copy()

    return _apply_brand_rules(df)


def load_facebook(cfg: PrepConfig) -> pd.DataFrame:
    fb_clean_dir = repair_facebook_dir(cfg)
    files = load_folder_files(fb_clean_dir, "*.json")
    if not files:
        raise FileNotFoundError(f"No cleaned JSON files found in: {fb_clean_dir}")

    page_likes_map = load_facebook_page_likes(cfg)

    parts = []
    for p in files:
        raw = read_facebook_json_file(p)

        df = pd.DataFrame(index=raw.index)
        df["platform"] = "Facebook"

        df["post_id"] = col_or_default(raw, "feedbackId", "").astype(str).apply(normalize_id_string)
        df["brand"] = col_or_default(raw, "user.name", "").astype(str)
        df["timestamp"] = parse_timestamp(col_or_default(raw, "time", np.nan), cfg)
        df["caption"] = col_or_default(raw, "text", "").astype(str)
        df["media_type"] = infer_facebook_media_type(raw)

        df["likes"] = to_numeric(col_or_default(raw, "likes", 0)).fillna(0)
        df["comments"] = to_numeric(col_or_default(raw, "comments", 0)).fillna(0)
        df["shares"] = to_numeric(col_or_default(raw, "shares", 0)).fillna(0)
        df["saves"] = np.nan

        df["views"] = to_numeric(col_or_default(raw, "viewsCount", np.nan))
        df.loc[df["media_type"] != "video", "views"] = np.nan

        df["media_url"] = col_or_default(raw, "url", "").astype(str)
        empty_mu = df["media_url"].fillna("").astype(str).str.strip().eq("")
        df.loc[empty_mu, "media_url"] = col_or_default(raw, "media.0.url", "").astype(str).loc[empty_mu]

        df["followers"] = np.nan
        if page_likes_map:
            fb_url = col_or_default(raw, "facebookUrl", "").astype(str).map(normalize_url)
            in_url = col_or_default(raw, "inputUrl", "").astype(str).map(normalize_url)
            fb_follow = fb_url.map(page_likes_map)
            in_follow = in_url.map(page_likes_map)
            df["followers"] = fb_follow.where(~fb_follow.isna(), in_follow)

        df["post_id"] = df["post_id"].fillna("").astype(str).str.strip()
        df = df[df["post_id"].str.len() > 0].copy()

        for c in ["platform", "post_id", "brand", "caption", "media_type", "media_url"]:
            df[c] = make_excel_safe_text(df[c])

        parts.append(_apply_brand_rules(df))

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_tiktok(cfg: PrepConfig) -> pd.DataFrame:
    files = load_folder_files(cfg.tiktok_dir, "*.csv")
    if not files:
        raise FileNotFoundError(f"No CSV files found in TikTok folder: {cfg.tiktok_dir}")

    parts = []
    for p in files:
        raw = read_csv_file(p, cfg)

        url = col_or_default(raw, "video_url", "").fillna("").astype(str).str.strip()
        mask = url.str.match(_TIKTOK_URL_RE)
        raw = raw.loc[mask].copy()

        df = pd.DataFrame(index=raw.index)
        df["platform"] = "TikTok"

        df["post_id"] = col_or_default(raw, "video_url", "").astype(str).apply(normalize_id_string)
        df["brand"] = col_or_default(raw, "brand", "").astype(str)
        df["timestamp"] = parse_timestamp(col_or_default(raw, "time", np.nan), cfg)

        cap_series = col_or_default(raw, "caption_text", np.nan)
        if cap_series.isna().all():
            cap_series = col_or_default(raw, "caption_full", "")
        else:
            cap_series = cap_series.where(
                cap_series.notna(),
                col_or_default(raw, "caption_full", ""),
            )

        df["caption"] = cap_series.astype(str).map(clean_tiktok_caption)

        tt_login_re = re.compile(
            r"sign up for an account|log back into tiktok|create an account to discover real people",
            flags=re.IGNORECASE,
        )
        df = df[~df["caption"].str.contains(tt_login_re, na=False)].copy()

        df["media_type"] = "video"
        df["media_url"] = col_or_default(raw, "video_url", "").astype(str)

        df["likes"] = to_numeric(col_or_default(raw, "likes", 0)).fillna(0)
        df["comments"] = to_numeric(col_or_default(raw, "comments", 0)).fillna(0)
        df["shares"] = 0.0
        df["saves"] = to_numeric(col_or_default(raw, "saves", 0)).fillna(0)

        df["views"] = to_numeric(col_or_default(raw, "views_grid", np.nan))
        df["followers"] = to_numeric(col_or_default(raw, "followers", np.nan))

        df["post_id"] = df["post_id"].fillna("").astype(str).str.strip()
        df = df[df["post_id"].str.len() > 0].copy()

        for c in ["platform", "post_id", "brand", "caption", "media_type", "media_url"]:
            df[c] = make_excel_safe_text(df[c])

        parts.append(_apply_brand_rules(df))

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# =========================================================
# 6) BRAND REGEX HELPERS
# =========================================================

BRAND_WORD_RE = (
    r"(?:"
    r"prada|"
    r"gucci|"
    r"louis\s+vuitton|lv|"
    r"saint\s+laurent|ysl|"
    r"ralph\s+lauren|polo\s+ralph\s+lauren|"
    r"hugo\s+boss|boss|"
    r"tommy\s+hilfiger|tommy|"
    r"ted\s+baker|"
    r"zara|"
    r"mango|"
    r"bershka|"
    r"h\s*&\s*m|h\s+and\s+m|h&m|hm|"
    r"hennes\s*&\s+mauritz|hennes\s+and\s+mauritz|hennes\s+mauritz"
    r")"
)

BRAND_TAG_RE = (
    r"(?:"
    r"prada|"
    r"gucci|"
    r"louisvuitton|lv|"
    r"saintlaurent|ysl|"
    r"ralphlauren|poloralphlauren|"
    r"hugoboss|boss|"
    r"tommyhilfiger|tommy|"
    r"tedbaker|"
    r"zara|"
    r"mango|"
    r"bershka|"
    r"hm|hennesmauritz"
    r")"
)

SEASON_CODE_RE = r"(?:fw|aw|ss|pf|ps|prefall|prespring|pre[- ]?fall|pre[- ]?spring|pre[- ]?summer|a\/w|f\/w|s\/s)\s?(?:20)?(?:24|25)"
SEASON_WORD_RE = r"(?:fall|spring|autumn|summer|winter)\s?(?:20)?(?:24|25)"

BEAUTY_BRAND_TAG_RE = rf"(?:{BRAND_TAG_RE})(?:beauty|makeup|fragrance|fragrances)"
HOME_BRAND_TAG_RE = rf"(?:{BRAND_TAG_RE})(?:home)"


# =========================================================
# 7) OBJECT GROUPS
# =========================================================

GARMENT_RE = (
    r"(?:"
    r"dress(?:es)?|shirt(?:s)?|top(?:s)?|shorts?|skirt(?:s)?|"
    r"trouser(?:s)?|jeans|jacket(?:s)?|coat(?:s)?|"
    r"knit(?:wear|s)?|suit(?:s)?|tuxedo|"
    r"lingerie|underwear|sweater(?:s)?|cardigan|leggings|outerwear"
    r")"
)

FABRIC_RE = r"(?:denim|leather|linen|wool|cotton|silk|jersey|knit|knitwear)"

FOOTWEAR_RE = (
    r"(?:"
    r"loafer(?:s)?|boot(?:s)?|heel(?:s)?|pump(?:s)?|"
    r"slingback(?:s)?|sneaker(?:s)?|flat(?:s)?|sandal(?:s)?|"
    r"moccasin(?:s)?|slides?|slippers?|schlappen?"
    r")"
)

BAG_RE = (
    r"(?:"
    r"bag(?:s)?|handbag|clutch|tote|bucket\s+bag|"
    r"shoulder\s+bag|mini\s+shoulder\s+bag|crossbody|pouch|wallet|carry-all"
    r")"
)

JEWELRY_RE = (
    r"(?:"
    r"jewell?ery|fine\s+jewell?ery|ring(?:s)?|earrings?|bracelet(?:s)?|"
    r"necklace(?:s)?|pendant(?:s)?|bangle(?:s)?|cuff(?:s)?|"
    r"chain(?:s)?|choker|brooch(?:es)?|charms?|anklet(?:s)?"
    r")"
)

WATCH_RE = (
    r"(?:"
    r"watch(?:es)?|wristwatch(?:es)?|timepiece(?:s)?|"
    r"watch\s+collection|watch\s+design|watchmaking|horology|statement\s+watch"
    r")"
)

BEAUTY_PRODUCT_RE = (
    r"(?:"
    r"lipstick(?:s)?|lip\s+gloss|lip\s+oil|lip\s+liner|lip\s+tint|"
    r"mascara|lashes?|brow(?:s)?|eyeshadow|eyeliner|kajal|"
    r"foundation|concealer|blush|bronzer|highlighter|powder|"
    r"fragrance|perfume|parfum|skincare|make[\s-]?up|cosmetics?|"
    r"hair\s+perfume|hair\s+shine|hair\s+shine\s+mist|hair\s+routine|"
    r"hair\s+spray|volumizing\s+mousse|curl\s+activator|"
    r"rouge(?:\s+à\s+lèvres)?"
    r")"
)

HOME_OBJECT_RE = (
    r"(?:"
    r"tablecloth|napkins|storage|porcelain|plate(?:s)?|bowl(?:s)?|cup(?:s)?|"
    r"candle(?:s)?|cushion(?:\s+covers?)?|vase(?:s)?|wall\s+art|tableware|"
    r"towel(?:s)?|throw\s+pillows?|pillows?|blanket(?:s)?|bedding"
    r")"
)

APPAREL_RE = rf"(?:{GARMENT_RE}|{FABRIC_RE})"
ACCESSORY_OBJ_RE = rf"(?:{BAG_RE}|{FOOTWEAR_RE}|eyewear|sunglasses|shades|frame(?:s)?|hat|cap|belt|scarf|gloves?|foulard)"
FASHION_OBJ_RE = rf"(?:{APPAREL_RE}|{ACCESSORY_OBJ_RE})"
HOME_PROMO_OBJ_RE = rf"(?:{HOME_OBJECT_RE})"
PRODUCT_CONTEXT_RE = rf"(?:{FASHION_OBJ_RE}|{HOME_PROMO_OBJ_RE}|{BEAUTY_PRODUCT_RE}|beauty|fragrance|perfume|parfum|hair)"
BRAND_LINE_RE = r"(?:beauty|make[\s-]?up|skincare|fragrance|fragrances|perfume|parfum|hair|haircare|hair care|cosmetics?|home|home decor|tableware|interior)"
PERSON_NAME_RE = r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"

# =========================================================
# 8) CONTEXT GROUPS
# =========================================================

STYLE_TERM_RE = (
    r"(?:"
    r"style|styles|styling|"
    r"look|looks|looking|"
    r"outfit|outfits|"
    r"fashion|"
    r"wardrobe|wardrobes|"
    r"dressing|"
    r"layer|layers|layering|"
    r"silhouette|silhouettes|"
    r"fit|fits|fitted|"
    r"tailoring|tailored|"
    r"ensemble|ensembles|"
    r"aesthetic|aesthetics|"
    r"trend|trends|trending"
    r")"
)

STYLE_ADJ_RE = (
    r"(?:"
    r"casual(?:ly|s)?|"
    r"relax(?:ed|ing|edly)?|"
    r"sophisticat(?:ed|ion|ions)?|"
    r"easygoing|"
    r"elevat(?:ed|ing|ion)?|"
    r"timeless(?:ly)?|"
    r"modern(?:ly)?|"
    r"classic(?:ally|s)?|"
    r"effortless(?:ly)?|"
    r"understat(?:ed|ement)?|"
    r"sporty|"
    r"retro"
    r")"
)

PROMO_STRONG_RE = (
    r"(?:"
    r"new in|new arrivals?|just in|"
    r"shop(?:\s+now)?|shop the look|"
    r"link in bio|via the link in bio|"
    r"available now|now available|online now|"
    r"in store|in stores|in store and online|in stores and online|"
    r"available on|available in|available at|available from|"
    r"out now|"
    r"now open|is now open|"
    r"discover more|explore more|check out|"
    r"get it at|get it now|"
    r"gift guide|the gift guide|the perfect gift|occasion shop|"
    r"new season|"
    r"new looks?|new styles?|new trends?|"
    r"latest trends?|"
    r"must-have|must-haves|"
    r"final call|"
    r"(?:get\s+)?up\s+to\s+-?\d{1,3}%\s*off|"
    r"-?\d{1,3}%\s*off|"
    r"save\s+-?\d{1,3}%"
    r")"
)

PROMO_MEDIUM_RE = (
    r"(?:"
    r"new|latest|"
    r"discover(?:ing|ed)?|"
    r"explore(?:ing|d)?|"
    r"available|"
    r"drop(?:s|ped|ping)?|"
    r"launch(?:es|ed|ing)?|"
    r"unveil(?:s|ed|ing)?|"
    r"trending|"
    r"collection(?:s)?|"
    r"edit(?:s)?|"
    r"is here|are here|"
    r"has arrived|have arrived|just arrived|"
    r"seasonal updates?"
    r")"
)

PROMO_TAG_RE = (
    r"(?:"
    r"newin|newarrival|newarrivals|justin|nowavailable|shopnow|"
    r"newcollection|newedit|summeredit|giftguide|"
    r"(?:zara|mango|bershka|hm|hennesmauritz|prada|gucci|louisvuitton|lv|"
    r"saintlaurent|ysl|ralphlauren|poloralphlauren|hugoboss|boss|"
    r"tommyhilfiger|tommy|tedbaker)"
    r"(?:newin|newarrivals?|collection|edit|beauty|home)"
    r")"
)

RETAIL_SIGNAL_RE = (
    r"(?:"
    r"shop(?:\s+now)?|shop the look|"
    r"link in bio|via the link in bio|"
    r"available now|now available|online now|"
    r"in store|in stores|in store and online|in stores and online|"
    r"available on|available in|available at|available from|"
    r"visit us today|find your set|find your look|find your style|"
    r"out now|now open|is now open|"
    r"get it at|get it now"
    r")"
)

SEASONAL_RETAIL_RE = (
    r"(?:"
    r"gift guide|the gift guide|the perfect gift|occasion shop|"
    r"new season|seasonal pieces?|transitional pieces?|workwear pieces?|"
    r"key pieces|current crush|fresh fits?|fresh looks?|"
    r"summer dresses?|summer essentials?|swim essentials?|"
    r"matching sets|work wardrobe|return to work outfit|"
    r"capsule|holiday capsule|studio holiday capsule|"
    r"monochrome collection|ski collection|summer edit|"
    r"collection|collections|edition|edits?"
    r")"
)

INSPO_TERM_RE = (
    r"(?:"
    r"inspo|"
    r"inspiration(?:al)?|"
    r"inspired|"
    r"mix(?:,|\s+and\s+)match|"
    r"mixing\s+and\s+matching|"
    r"mix\s+match\s+repeat|"
    r"how\s+many\s+combos|"
    r"combo|combos|"
    r"repeat|"
    r"style\s+inspiration|"
    r"outfit\s+inspiration|"
    r"wardrobe\s+inspiration|"
    r"style\s+idea(?:s)?|"
    r"style\s+guide"
    r")"
)

DAY_MOOD_RE = (
    r"(?:"
    r"rainy\s+days?|sunny\s+days?|summer\s+trip|summery|holiday|vacation|getaway|weekend|"
    r"evening|night|morning|afternoon|sunrise|sunset|golden\s+night|golden\s+hour|"
    r"that\s+time\s+of\s+year|endless\s+days\s+of\s+summer|"
    r"season|seasons?|summer\s+season|winter\s+season|fall\s+season|spring\s+season|"
    r"hot\s+season|warm\s+season|cold\s+season|beach\s+season|pool\s+season|"
    r"sweater\s+weather|rainy\s+season|sunny\s+season|"
    r"cosy\s+season|cozy\s+season|holiday\s+season|festive\s+season|"
    r"summer\s+mood|winter\s+mood|fall\s+mood|spring\s+mood|"
    r"seasonal\s+mood|seasonal\s+vibes?|summer\s+breeze|summer'?s\s+calling|"
    r"first\s+dip(?:\s+of\s+the\s+summer)?|first\s+signs\s+of\s+summer|"
    r"good\s+morning(?:\s+[a-z0-9._-]+)?|good\s+night(?:\s+[a-z0-9._-]+)?|"
    r"festival(?:-|\s)?ready|vacation\s+mode|holiday\s+mode|"
    r"out\s+in\s+the\s+heat|on\s+the\s+go|just\s+passing\s+through|"
    r"waterside|poolside|beachside|city\s+strolls?|city\s+moments?|"
    r"summer\s+wish\s+list|summer\s+story|summer\s+beauty|la\s+vie\s+douce"
    r")"
)

EXPERIENCE_AESTHETIC_RE = (
    r"(?:"
    r"summer\s+vibes?|"
    r"seasonal\s+colou?rs?|"
    r"transitional\s+style|"
    r"simple\s+minimal|"
    r"subtle\s+statements?|"
    r"first\s+dip(?:\s+of\s+the\s+summer)?|"
    r"first\s+signs\s+of\s+summer|"
    r"out\s+in\s+the\s+heat|"
    r"summer'?s\s+calling|"
    r"summer\s+beauty|"
    r"summer\s+wish\s+list|"
    r"la\s+vie\s+douce|"
    r"on\s+the\s+go|"
    r"just\s+passing\s+through|"
    r"city\s+moments?|"
    r"soft\s+layers?,\s*slower\s+days|"
    r"living\s+that\s+boho\s+vibe|"
    r"caught\s+in\s+a\s+boho\s+moment|"
    r"port\s+sunsets?|"
    r"chillin['’]?\s+on\s+a\s+breeze|"
    r"hot\s+girls?\s+summer|"
    r"city\s+queen\s+vibes?|"
    r"pumpkin\s+spice|"
    r"coziness\s+unlocked|"
    r"good\s+vibes?|"
    r")"
)

BTS_RE = r"(?:behind the scenes|backstage|hinter den kulissen)"

EXPERIENCE_VERB_RE = (
    r"(?:"
    r"celebrat(?:e|es|ed|ing)|"
    r"enjoy(?:s|ed|ing)?|"
    r"embrac(?:e|es|ed|ing)|"
    r"welcom(?:e|es|ed|ing)|"
    r"discover(?:s|ed|ing)?|"
    r"experienc(?:e|es|ed|ing)|"
    r"explor(?:e|es|ed|ing)|"
    r"shar(?:e|es|ed|ing)|"
    r"captur(?:e|es|ed|ing)|"
    r"creat(?:e|es|ed|ing)|"
    r"elevate(?:s|d|ing)?|"
    r"step(?:s|ped|ping)?\s+into|"
    r"ring(?:s|ing|ed)?\s+in|"
    r"bring(?:s|ing)?|"
    r"make(?:s|ing)?|"
    r"feel(?:s|ing)?|"
    r"live(?:s|d|ing)?|"
    r"move(?:s|d|ing)?|"
    r"start(?:s|ed|ing)?|"
    r"begin(?:s|ning)?|"
    r"honou?r(?:s|ed|ing)?|"
    r"appreciat(?:e|es|ed|ing)?|"
    r"enchant(?:s|ed|ing)?"
    r")"
)

EXPERIENCE_NOUN_RE = (
    r"(?:"
    r"moment(?:s)?|memory|memories|journey|journeys|adventure(?:s)?|"
    r"escape|escapes|experience(?:s)?|mood|moods|vibe(?:s)?|story|stories|"
    r"dream(?:s)?|celebration(?:s)?|lifestyle|holiday|weekend|getaway|vacation|"
    r"sunshine|breeze|sunset|sunrise|"
    r"day off|day on the town|"
    r"night|day|morning|"
    r"city strolls?|city moments?|"
    r"love|joy|energy|spirit|season|summer|winter|spring|fall|autumn"
    r")"
)

EVENT_RE = (
    r"(?:"
    r"fashion\s?week|paris\s+fashion\s+week|pfw|"
    r"nyfw|new\s+york\s+fashion\s+week|"
    r"lfw|london\s+fashion\s+week|"
    r"mfw|milan\s+fashion\s+week|"
    r"met\s+gala|golden\s+globes?|oscars?|"
    r"design\s+week|milan\s+design\s+week|"
    r"academy\s+museum\s+gala|costume\s+institute\s+gala|venice\s+film\s+festival"
    r")"
)

EXCLUSIVE_CONTEXT_RE = r"(?:exclusive|private|members?\s+only|by invitation|invite only|limited edition|limited drop)"

COLLAB_CONTEXT_RE = (
    r"(?:"
    r"collab(?:oration)?|"
    r"in collaboration with|"
    r"in partnership with|"
    r"partner(?:ship)?|"
    r"co-created with|"
    r"created with|"
    r"designed with|"
    r"capsule with|"
    r"featuring|"
    r"starring|"
    r"joined by|"
    r"with special guest|"
    r"with guest|"
    r"friend of the house|"
    r"friends of the house|"
    r"house ambassador|"
    r"global ambassador|"
    r"brand ambassador|"
    r"ambassador|"
    r"curated by|"
    r"a project curated by|"
    r"officially licensed"
    r")"
)

HERITAGE_CONTEXT_RE = r"(?:heritage|legacy|our story|brand story|archive(?:s)?|iconic|anniversary|craftsmanship|atelier)"


# =========================================================
# 9) REGEX COMPILER
# =========================================================

def _compile_union_regex(terms: List[str]) -> re.Pattern:
    clean = [str(t).strip() for t in terms if str(t).strip()]

    bad_terms = []
    for t in clean:
        try:
            re.compile(t, flags=re.IGNORECASE | re.UNICODE)
        except re.error as e:
            bad_terms.append((t, str(e)))

    if bad_terms:
        print("\n[REGEX ERROR] Invalid terms found:")
        for term, err in bad_terms:
            print(f"  TERM: {term}")
            print(f"  ERROR: {err}")
        raise ValueError(
            "Invalid regex term(s) found in keyword dictionary. See printed terms above."
        )

    pat = "|".join(f"(?:{t})" for t in clean) if clean else r"$a"
    return re.compile(pat, flags=re.IGNORECASE | re.UNICODE)


# =========================================================
# 10) VERTICALS
# =========================================================

VERTICAL_REGEX_DEFS = {
    "vertical_fashion": [
        rf"\b(?:{GARMENT_RE}|{FABRIC_RE})\b",
        rf"\b(?:{SEASON_CODE_RE}|{SEASON_WORD_RE})\b",
        rf"\b(?:{STYLE_TERM_RE})\b",
        rf"\b(?:{STYLE_ADJ_RE})\s+(?:{STYLE_TERM_RE}|{GARMENT_RE})\b",
        r"\b(?:fashion|womenswear|menswear|kidswear|ready[- ]to[- ]wear|tailoring|suiting|outerwear|swimwear|knitwear|formalwear|athleisure)\b",
        r"\b(?:summer wardrobe|work wardrobe|return to work outfit|summer dresses?|summer edit|swim essentials?|matching sets|linen suiting|classic tailoring)\b",
        r"\b(?:weekly outfit inspo|5 days,\s*5 looks?)\b",
        r"\b(?:which outfit would you choose|summer wardrobes? (?:are|is) in full swing)\b",
        r"\b(?:classic summer|summer look(?:s)?|summer outfit(?:s)?)\b",
        r"\b(?:tailored to make a statement)\b",
        r"\b(?:lightweight .* jackets?|jackets? for rainy days|cold weather layering)\b",
        r"\b(?:outfits?\s+in\s+(?:paris|milan|london|new york|seoul))\b",
    ],
    "vertical_beauty": [
        rf"#(?:{BEAUTY_BRAND_TAG_RE})\b",
        rf"\b(?:{BEAUTY_BRAND_TAG_RE})\b",
        rf"\b(?:{BRAND_WORD_RE})\s+(?:beauty|makeup|skincare|fragrance|perfume|parfum|cosmetics?|hair|hair care|haircare)\b",
        rf"\b(?:{BEAUTY_PRODUCT_RE})\b",
        r"\b(?:beauty|make[\s-]?up|cosmetics?|skincare|fragrance|perfume|parfum|scent|selfcare)\b",
        r"\b(?:hair collection|hair curl collection|curl collection|hair care routine|care routine)\b",
        r"\b(?:glowing skin|shimmering eyes|bold lips|great hair,\s*great style)\b",
    ],
    "vertical_jewelry_watches": [
        rf"\b(?:{JEWELRY_RE}|{WATCH_RE})\b",
        r"\b(?:sparkling statement)\b.{0,20}\b(?:jewell?ery)\b",
    ],
    "vertical_accessories": [
        rf"\b(?:{ACCESSORY_OBJ_RE}|{JEWELRY_RE}|{WATCH_RE})\b",
        rf"\b(?:{BRAND_WORD_RE})\b.{0,20}\b(?:{ACCESSORY_OBJ_RE}|{JEWELRY_RE}|{WATCH_RE})\b",
        rf"\b(?:{ACCESSORY_OBJ_RE}|{JEWELRY_RE}|{WATCH_RE})\b.{0,20}\b(?:{BRAND_WORD_RE})\b",
        rf"#(?:{BRAND_TAG_RE})(?:sunglasses|bag|bags|shoe|shoes|sneaker|sneakers)\b",
        r"\b(?:lvsneakerina|lv sunglasses|classic oxford|oxford shoe|pool slides?|summer sandals?)\b",
    ],
    "vertical_home": [
        rf"#(?:{HOME_BRAND_TAG_RE})\b",
        rf"\b(?:{HOME_BRAND_TAG_RE})\b",
        rf"\b(?:{BRAND_WORD_RE})\s+home\b",
        rf"\b(?:{HOME_OBJECT_RE})\b",
        rf"\b(?:{BRAND_WORD_RE})\b.{0,20}\b(?:{HOME_OBJECT_RE}|home|home decor|tableware|interior)\b",
        rf"\b(?:{HOME_OBJECT_RE})\b.{0,20}\b(?:{BRAND_WORD_RE})\b",
        r"\b(?:home decor|home collection|home tour|interior design|luxury decor|tableware)\b",
    ],
}

VERTICAL_PATTERNS = {
    k: _compile_union_regex(v) for k, v in VERTICAL_REGEX_DEFS.items()
}


# =========================================================
# 11) CONTENT
# =========================================================

CONTENT_REGEX_DEFS = {
    "content_product_promo": {
        "include": [
            rf"\b(?:{PROMO_STRONG_RE})\b",
            rf"\b(?:{PROMO_MEDIUM_RE})\b",
            rf"(?:#|\b)(?:{PROMO_TAG_RE})\b",
            rf"\b(?:{SEASONAL_RETAIL_RE})\b",
            r"\b(?:discover the latest trends|explore the latest trends)\b",
            r"\b(?:must-have|must-haves|the finishing touch|get the look|find the perfect look)\b",
        ],
        "exclude": [
            rf"\b(?:{HERITAGE_CONTEXT_RE})\b",
            rf"\b(?:{EVENT_RE})\b",
        ],
    },
    "content_lifestyle_experience": {
        "include": [
            r"\b(?:a day in|a day with|back to the city|on the move|on-the-go|golden hour|poolside|beach|by the coast|set sail|fun in the sun|ready, set, sunshine)\b",
            r"\b(?:travel|getaway|vacation|escape|packing situation|slow days|time well spent|spending time together|but first, coffee|a walk in)\b",
            r"\b(?:sunbathing|resort|make an entrance|is a lifestyle|summer in town|what is love|happy new year|happy holidays|Sliding into 2025|#happynewyear|festive season)\b",
            r"\b(?:state of mind|frame of mind|come with me|join me|outfit of the day|everyday look|everyday wear|good vibes)\b",
            r"\b(?:made for warm days|carefree|easy, breezy|the waves are calling|paradise found|summer love|summer approved)\b",
            r"\b(?:family and friends|party|best friend|new memories|main character|kickstart your week)\b",
            r"\b(?:pov|dresstoimpress)\b",
            r"\b(?:outfits?\s+in\s+(?:paris|milan|london|new york|seoul))\b",
            r"\bit'?s that time of year\b",
            r"\b(?:meet the models|meet the cast|meet the team|meet the artist|meet the designer)\b",
            r"\b(?:first\s+dip(?:\s+of\s+the\s+summer)?|first\s+signs\s+of\s+summer|summer'?s\s+calling|summer\s+wish\s+list|just\s+passing\s+through|on\s+the\s+go|out\s+in\s+the\s+heat|one\s+for\s+me,\s*one\s+for\s+a\s+friend|waterside\s+fit\s+check|la\s+vie\s+douce)\b",
            r"first\s+signs\s+of\s+summer|",
            r"\b(?:a day in|a day with|back to the city|on the move|on-the-go|golden hour|poolside|beach|by the coast|set sail|fun in the sun|ready, set, sunshine)\b",
            r"\b(?:travel|getaway|vacation|escape|packing situation|slow days|time well spent|spending time together|but first, coffee|a walk in)\b",
            r"\b(?:sunbathing|resort|make an entrance|is a lifestyle|summer in town|what is love|happy new year|happy holidays|sliding into 2025|#happynewyear|festive season)\b",
            r"\b(?:state of mind|frame of mind|come with me|join me|outfit of the day|everyday look|everyday wear|good vibes)\b",
            r"\b(?:made for warm days|carefree|easy, breezy|the waves are calling|paradise found|summer love|summer approved)\b",
            r"\b(?:family and friends|party|best friend|new memories|main character|kickstart your week)\b",
            r"\b(?:pov|dresstoimpress)\b",
            r"\b(?:outfits?\s+in\s+(?:paris|milan|london|new york|seoul))\b",
            r"\bit'?s that time of year\b",
            r"\b(?:meet the models|meet the cast|meet the team|meet the artist|meet the designer)\b",
            r"summer'?s\s+calling|",
            r"summer\s+wish\s+list|",
            r"just\s+passing\s+through|",
            r"on\s+the\s+go|",
            r"out\s+in\s+the\s+heat|",
            r"one\s+for\s+me,\s*one\s+for\s+a\s+friend|",
            r"waterside\s+fit\s+check|",
            r"la\s+vie\s+douce",
        ],
        "exclude": [
            rf"\b(?:{HERITAGE_CONTEXT_RE})\b",
            rf"\b(?:{EVENT_RE})\b",
        ],
    },
    "content_brand_identity_heritage": {
        "include": [
            rf"\b(?:{HERITAGE_CONTEXT_RE})\b",
            r"\b(?:founded|established|since\s*\d{4}|how it all started|a time of beginnings|story dedicated to|origins?)\b",
            r"\b(?:creative director|artistic director|designed by|directed by|photographed by)\b.{0,40}\b(?:heritage|legacy|archive(?:s)?|iconic|anniversary|craftsmanship|atelier|history|origins?)\b",
            r"\b(?:heritage|legacy|archive(?:s)?|iconic|anniversary|craftsmanship|atelier|history|origins?)\b.{0,40}\b(?:creative director|artistic director|designed by|directed by|photographed by)\b",
            r"\bby\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b.{0,40}\b(?:heritage|legacy|archive(?:s)?|iconic|anniversary|craftsmanship|atelier|history|origins?)\b",
            r"\b(?:heritage|legacy|archive(?:s)?|iconic|anniversary|craftsmanship|atelier|history|origins?)\b.{0,40}\bby\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b",
            r"\b(?:creative director|artistic director|designed by|directed by|photographed by)\b.{0,40}\b(?:since\s+\d{4}|founded\s+in\s+\d{4}|\d{1,3}(?:st|nd|rd|th)?\s+anniversary|\d{1,3}\s+years?\s+of)\b",
            r"\bby\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b.{0,40}\b(?:since\s+\d{4}|founded\s+in\s+\d{4}|\d{1,3}(?:st|nd|rd|th)?\s+anniversary|\d{1,3}\s+years?\s+of)\b",
            r"\b(?:making of|behind the craft|handcrafted|artisanal|made by hand|hand-painted|hand-knit|hand-spun|hand-dyed)\b",
            r"\b(?:design process|pattern creation|sketch(?:es)?|stitch(?:es)?|sewin(?:g)?|cutting|assembly|prototype|techniques?)\b",
            r"\b(?:history|brand history|house history|year anniversary)\b",
            r"\b\d{1,3}(?:st|nd|rd|th)?\s+anniversary\b",
            r"\b(?:for|over)\s+\d{1,3}\s+years\b",
            r"\b\d{1,3}\s+years?\s+of\b",
            r"\b(?:since|founded in)\s+\d{4}\b",
            r"\b\d{1,3}\s+years?\s+ago\b",
            r"\d{1,3}(?:st|nd|rd|th)\s+anniversary",
            r"\b\d{1,3}\s+years?\s+ago\b",
            r"\bdecades?\s+ago\b",
            r"founded\s+in\s+\d{4}",
            r"since\s+\d{4}",
            r"founder|founded by",
            r"\b(?:materials?|natural textures|tactility|precision|precision in every layer|porcelain-making|gold leafing)\b",
            r"\bdiscover the meaning behind\b",
            rf"\bhappy birthday,\s*{BRAND_TAG_RE}\b",
            r"\byou inspire us every day\b",
            r"\bphoto circa \d{4}\b",
        ],
        "exclude": [],
    },
    "content_exclusivity_scarcity": {
        "include": [
            rf"\b(?:{EXCLUSIVE_CONTEXT_RE})\b",
            r"\b(?:invitation|invitation sealed|private preview|exclusive preview|private appointment|private shopping)\b",
            r"\b(?:waitlist|only \d+ pieces|numbered|custom-made|one-off|one of a kind)\b",
            r"\b(?:available exclusively|exclusive online|online exclusive|store exclusive)\b",
            r"\b(?:selected stores?|selected markets?|only online|available in selected stores|available in selected markets)\b",
            r"\b(?:while supplies last|until sold out|selling fast)\b",
            r"\bit'?s giving private view\b",
            r"\b(?:private view|private event|private experience)\b",
        ],
        "exclude": [
            rf"\b(?:{EVENT_RE})\b",
        ],
    },
    "content_event_runway": {
        "include": [
            rf"\b(?:{EVENT_RE})\b",
            r"\b(?:runway|catwalk|show|show space|showspace|premiere|launch event|store opening|grand opening|reopening)\b",
            r"\b(?:streaming|live stream|livestream|watch live)\b",
            r"\b(?:jan|feb|mar|march|apr|april|may|jun|june|jul|july|aug|sep|sept|oct|nov|dec)\b.{0,15}\b\d{1,2}(?:th|st|nd|rd)?\b",
            r"\b(?:season\s+\d+|studio)\b.{0,25}\b(?:join us|streaming|live)\b",
            rf"\b(?:{BRAND_WORD_RE})(?:'s)?\b.{{0,20}}\b(?:fall|spring|autumn|summer|pre[- ]?fall|pre[- ]?spring|pre[- ]?summer|fw|aw|ss|s\/s|f\/w|a\/w)\s?(?:20)?(?:24|25)\b",
            rf"#(?:{BRAND_TAG_RE})(?:fw|ss|aw|prefall|prespring|pf|ps)(?:20)?(?:24|25)\b",
            rf"#(?:{BRAND_TAG_RE})(?:fall|spring|summer|autumn)(?:20)?(?:24|25)\b",
            r"\b(?:backstage|behind the scenes)\b.{0,20}\b(?:runway|show|fashion week|pfw)\b",
            r"\b(?:summer 24|summer 25|fall 24|fall 25|winter 25|spring 25|ss ?\d{2,4}|aw ?\d{2,4}|fw ?\d{2,4}|a\/w\s?\d{2,4}|f\/w\s?\d{2,4}|s\/s\s?\d{2,4})\b",
            r"\b(?:women['’]s summer 25|women['’]s winter 25|men['’]s winter 25|spring summer 2025|fall winter\s?\d{2,4}|spring summer\s?\d{2,4})\b",
        ],
        "exclude": [
            r"\b(?:show us|showing|show your look)\b",
        ],
    },
    "content_community_interaction": {
        "include": [
            r"\b(?:tag someone|tag a friend|tag your|tag yours|let us know|tell us|what do you think|what'?s your|which one|which look)\b",
            r"\b(?:comment below|leave a comment|drop a comment|tell us below)\b",
            r"\b(?:join us tonight|join us tomorrow|come join us|join the conversation)\b",
            r"\b(?:share your|share below|share yours|send this to|pick your favourite|pick a favourite)\b",
            r"\b(?:double tap|follow us|scan the qr|watch the replay|watch now|swipe through|in the comments)\b",
            r"\b(?:did you know|do you know|we'?d love to know|what are yours|which is your favourite|what'?s your favourite)\b",
            r"\b(?:vote for|vote now|vote below|vote in the comments)\b",
            r"\b(?:your turn|this or that|yay or nay|in or out|yes or no)\b",
            r"\b(?:would you wear|would you style|are you into|who'?s next)\b",
            r"\b(?:tell us your favourite|which one is your favourite)\b",
            r"\b(?:rate this outfit|guess the designers|guess the gift|guess who|can you guess|do you recognise the city)\b",
        ],
        "exclude": [],
    },
    "content_sustainability_responsibility": {
        "include": [
            (
                r"sustainab(?:le|ility)|"
                r"circular(?:\s+(?:fashion|design|program))?|"
                r"responsibl(?:e|y)\s+(?:fashion|sourcing|materials?)|"
                r"responsibly\s+sourced|"
                r"recycled(?:\s+(?:cotton|polyester|materials?))?|"
                r"organic(?:\s+cotton)?|"
                r"certified\s+materials?|"
                r"pre[- ]?owned|preowned|pre[- ]?loved|preloved|"
                r"resell|resale|reselling|"
                r"second[- ]?life|"
                r"second[- ]?hand|"
                r"reuse|reusing|"
                r"repair(?:\s+(?:service|program))?|"
                r"donate|donation|donating|"
                r"made\s+to\s+last|"
                r"built\s+to\s+last|"
                r"extend\s+the\s+life|"
                r"longer\s+life|"
                r"lower\s+impact|"
                r"reduced\s+impact|"
                r"environmental\s+impact|"
                r"lower\s+footprint|"
                r"reduce\s+our\s+footprint|"
                r"less\s+waste|"
                r"carbon\s+neutral|"
                r"carbon\s+negative|"
                r"climate\s+positive|"
                r"net\s+zero|"
                r"zero\s+emissions|"
                r"low\s+emissions|"
                r"cleaner\s+production|"
                r"green(?:er)?\s+process"
            )
        ],
        "exclude": [],
    },
    "content_collaboration": {
        "include": [
            # explizite Kollaboration
            r"\b[a-z0-9&._-]+\s+x\s+[a-z0-9&._-]+\b",
            r"\b(?:collab(?:oration)?|in collaboration with|in partnership with|co-created with|capsule with|officially licensed)\b",
            rf"\b(?:{BRAND_WORD_RE})\s+(?:brand\s+)?ambassador\b",

            # kampagnen-/kooperationsnahe Marker
            r"\b(?:campaign|capsule|launch(?:ing|ed)?|partner(?:ship)?|ambassador|beyourownboss)\b",
        ],
        "exclude": [],
},
}

CONTENT_PATTERNS = {
    k: {
        "include": _compile_union_regex(v.get("include", [])),
        "exclude": _compile_union_regex(v.get("exclude", [])) if v.get("exclude") else None,
    }
    for k, v in CONTENT_REGEX_DEFS.items()
}

CONTENT_PRIORITY = [
    "content_exclusivity_scarcity",
    "content_event_runway",
    "content_brand_identity_heritage",
    "content_collaboration",
    "content_product_promo",
    "content_lifestyle_experience",
]


# =========================================================
# 12) CAPTION NORMALIZATION
# =========================================================

def _normalize_caption_for_content(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.lower()
    s = s.str.replace(_URL_RE, " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def _normalize_caption_for_match(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.lower()
    s = s.str.replace(_URL_RE, " ", regex=True)
    s = s.str.replace(r"(?<!\w)#[\w_]+", " ", regex=True)
    s = s.str.replace(r"(?<!\w)@[\w_.]+", " ", regex=True)
    s = s.str.replace(r"[^a-z0-9\s]", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


# =========================================================
# 13) CONTENT CATEGORIES
# =========================================================

def add_content_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    cap_raw = df.get("caption", pd.Series([""] * len(df), index=df.index))
    cap_raw = cap_raw.fillna("").astype(str)
    cap = _normalize_caption_for_content(cap_raw)

    content_cols = list(CONTENT_PATTERNS.keys())

    for key, pats in CONTENT_PATTERNS.items():
        inc = cap.str.contains(pats["include"], regex=True, na=False)
        exc_pat = pats.get("exclude")
        if exc_pat is not None:
            exc = cap.str.contains(exc_pat, regex=True, na=False)
            flag = inc & (~exc)
        else:
            flag = inc
        df[key] = flag.astype(int)

    no_real_caption = (
        cap_raw.str.strip().eq("")
        | cap.str.strip().eq("")
        | cap.str.len().lt(4)
    )
    df.loc[no_real_caption, content_cols] = 0
    
    
    weak_signal_only = (
        cap.str.len() < 20
        & ~cap.str.contains(
            rf"\b(?:{PRODUCT_CONTEXT_RE}|{STYLE_TERM_RE}|{EVENT_RE}|{PROMO_STRONG_RE})\b",
            regex=True,
            na=False,
        )
        & ~cap.str.contains(
            r"\b(?:pfw|ss\d{2}|fw\d{2}|new in|summer|winter|spring|fall)\b",
            regex=True,
            na=False,
        )
    )

    df.loc[weak_signal_only, content_cols] = 0
    
    

    heritage_hit = df["content_brand_identity_heritage"].eq(1)
    event_hit = df["content_event_runway"].eq(1)

    promo_strong = cap.str.contains(rf"\b(?:{PROMO_STRONG_RE})\b", regex=True, na=False)
    promo_tag = cap.str.contains(rf"(?:#|\b)(?:{PROMO_TAG_RE})\b", regex=True, na=False)
    promo_medium_combo = (
        cap.str.contains(
            rf"\b(?:{PROMO_MEDIUM_RE}|{RETAIL_SIGNAL_RE}|{SEASONAL_RETAIL_RE})\b",
            regex=True,
            na=False,
        )
        & cap.str.contains(
            rf"\b(?:{PRODUCT_CONTEXT_RE}|{BRAND_LINE_RE})\b",
            regex=True,
            na=False,
        )
    )
    product_link_combo = (
        cap.str.contains(rf"\b(?:{PRODUCT_CONTEXT_RE})\b", regex=True, na=False)
        & cap_raw.str.contains(_URL_RE, regex=True, na=False)
    )

    promo_extra = (
        promo_strong
        | promo_tag
        | promo_medium_combo
        | product_link_combo
    ) & ~heritage_hit & ~event_hit

    df["content_product_promo"] = (
        df["content_product_promo"].eq(1) | promo_extra
    ).astype(int)

    experience_combo_a = (
        cap.str.contains(
            rf"\b(?:{DAY_MOOD_RE}|{EXPERIENCE_AESTHETIC_RE})\b",
            regex=True,
            na=False,
        )
        & cap.str.contains(
            rf"\b(?:{STYLE_TERM_RE}|{GARMENT_RE}|{ACCESSORY_OBJ_RE}|{FABRIC_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_combo_c = (
        cap.str.contains(rf"\b(?:{EXPERIENCE_VERB_RE})\b", regex=True, na=False)
        & cap.str.contains(rf"\b(?:{EXPERIENCE_AESTHETIC_RE})\b", regex=True, na=False)
        & cap.str.contains(
            rf"\b(?:{STYLE_TERM_RE}|{STYLE_ADJ_RE}|{GARMENT_RE}|{ACCESSORY_OBJ_RE}|{FABRIC_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_combo_d = (
        cap.str.contains(rf"\b(?:{EXPERIENCE_AESTHETIC_RE})\b", regex=True, na=False)
        & cap.str.contains(
            rf"\b(?:{STYLE_TERM_RE}|{STYLE_ADJ_RE}|{GARMENT_RE}|{ACCESSORY_OBJ_RE}|{FABRIC_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_combo_e = (
        cap.str.contains(rf"\b(?:{INSPO_TERM_RE})\b", regex=True, na=False)
        & cap.str.contains(
            rf"\b(?:{STYLE_TERM_RE}|{GARMENT_RE}|{ACCESSORY_OBJ_RE}|{FABRIC_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_combo_f = (
        cap.str.contains(rf"\b(?:{STYLE_TERM_RE})\b", regex=True, na=False)
        & cap.str.contains(
            rf"\b(?:{EXPERIENCE_NOUN_RE}|{DAY_MOOD_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_combo_h = (
        cap.str.contains(rf"\b(?:{INSPO_TERM_RE})\b", regex=True, na=False)
        & cap.str.contains(
            rf"\b(?:{STYLE_ADJ_RE}|{STYLE_TERM_RE}|{GARMENT_RE}|{ACCESSORY_OBJ_RE}|{FABRIC_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_combo_j = (
        cap.str.contains(rf"\b(?:{STYLE_TERM_RE})\b", regex=True, na=False)
        & cap.str.contains(rf"\b(?:{EXPERIENCE_NOUN_RE})\b", regex=True, na=False)
    )

    experience_combo_l = (
        cap.str.contains(rf"\b(?:{EXPERIENCE_AESTHETIC_RE})\b", regex=True, na=False)
        & cap.str.contains(rf"\b(?:{STYLE_ADJ_RE})\b", regex=True, na=False)
        & cap.str.contains(
            rf"\b(?:{STYLE_TERM_RE}|{GARMENT_RE}|{ACCESSORY_OBJ_RE}|{FABRIC_RE})\b",
            regex=True,
            na=False,
        )
    )

    experience_exclusion = (
        heritage_hit
        | event_hit
        | promo_strong
        | promo_tag
        | promo_medium_combo
        | product_link_combo
    )

    experience_extra = (
        experience_combo_a
        | experience_combo_c
        | experience_combo_d
        | experience_combo_e
        | experience_combo_f
        | experience_combo_h
        | experience_combo_j
        | experience_combo_l
    ) & ~experience_exclusion

    df["content_lifestyle_experience"] = (
        df["content_lifestyle_experience"].eq(1) | experience_extra
    ).astype(int)

    df.loc[experience_exclusion, "content_lifestyle_experience"] = 0

    bts_base = cap.str.contains(rf"\b(?:{BTS_RE})\b", regex=True, na=False)

    collab_explicit = cap.str.contains(
        r"\b(?:collab(?:oration)?|in collaboration with|in partnership with|co-created with|capsule with|officially licensed)\b",
        regex=True,
        na=False,
    )

    collab_x_pattern = cap.str.contains(
        r"\b[a-z0-9&._-]+\s+x\s+[a-z0-9&._-]+\b",
        regex=True,
        na=False,
    )

    collab_brand_ambassador = cap.str.contains(
        rf"\b(?:{BRAND_WORD_RE})\s+(?:brand\s+)?ambassador\b",
        regex=True,
        na=False,
    )

    # Person + Brand in räumlicher Nähe
    collab_brand_person_pair = cap_raw.str.contains(
        rf"(?:{PERSON_NAME_RE}).{{0,25}}(?:{BRAND_WORD_RE})|(?:{BRAND_WORD_RE}).{{0,25}}(?:{PERSON_NAME_RE})",
        regex=True,
        case=False,
        na=False,
    )

    # Kampagnen-/Kooperationskontext muss zusätzlich vorkommen
    collab_campaign_context = cap.str.contains(
        r"\b(?:campaign|capsule|launch(?:ing|ed)?|partner(?:ship)?|ambassador|beyourownboss|with)\b",
        regex=True,
        na=False,
    )

    collab_brand_person_context = collab_brand_person_pair & collab_campaign_context

    # spezielle starke Celebrity-/Campaign-Fälle mit Hashtag-Person
    collab_celeb_campaign = (
        cap_raw.str.contains(r"#[A-Z][a-z]+(?:[A-Z][a-z]+)+", regex=True, na=False)
        & cap.str.contains(
            r"\b(?:campaign|ambassador|beyourownboss|launch(?:ing|ed)?|partner(?:ship)?)\b",
            regex=True,
            na=False,
        )
    )

    collab_extra = (
        collab_explicit
        | collab_x_pattern
        | collab_brand_ambassador
        | collab_brand_person_context
        | collab_celeb_campaign
    )

    # reine Runway-/Event-Fälle sollen nicht als Collab primär dominieren
    collab_exclusion = event_hit & ~collab_explicit & ~collab_x_pattern

    df["content_collaboration"] = (
        (df["content_collaboration"].eq(1) | collab_extra)
        & ~collab_exclusion
    ).astype(int)


    event_extra = bts_base & cap.str.contains(
        rf"\b(?:{EVENT_RE}|runway|show|fashion week|pfw|nyfw|mfw|lfw|catwalk)\b",
        regex=True,
        na=False,
    )
    df["content_event_runway"] = (
        df["content_event_runway"].eq(1) | event_extra
    ).astype(int)

    heritage_extra = bts_base & cap.str.contains(
        r"\b(?:atelier|craft|craftsmanship|process|design process|archive|legacy|anniversary|studio)\b",
        regex=True,
        na=False,
    )
    df["content_brand_identity_heritage"] = (
        df["content_brand_identity_heritage"].eq(1) | heritage_extra
    ).astype(int)

    custom_exclusive = cap.str.contains(
        rf"\bcustom\b.{{0,20}}\b(?:{BRAND_WORD_RE})\b.{{0,25}}\b(?:{FASHION_OBJ_RE}|{JEWELRY_RE}|gown|look)\b|"
        rf"\b(?:{BRAND_WORD_RE})\b.{{0,20}}\bcustom\b.{{0,25}}\b(?:{FASHION_OBJ_RE}|{JEWELRY_RE}|gown|look)\b",
        regex=True,
        na=False,
    )
    df["content_exclusivity_scarcity"] = (
        df["content_exclusivity_scarcity"].eq(1) | custom_exclusive
    ).astype(int)

    interaction_phrase_direct = cap.str.contains(
        CONTENT_PATTERNS["content_community_interaction"]["include"],
        regex=True,
        na=False,
    )

    interaction_question_combo = (
        cap_raw.str.contains(r"\?", regex=True, na=False)
        & cap.str.contains(
            r"\b(?:what|which|who|where|when|would you|are you|do you|can you|is it|or)\b",
            regex=True,
            na=False,
        )
    )

    interaction_vote_combo = (
        cap_raw.str.contains(r"\?", regex=True, na=False)
        & cap.str.contains(
            r"\b(?:favourite|favorite|fav|fave|look|fit|style|bag|dress|one|winner|team)\b",
            regex=True,
            na=False,
        )
    )

    interaction_number_choice = cap.str.contains(
        r"\b(?:1\s+or\s+2|1,2\s+or\s+3|1\s*,\s*2\s*or\s*3|rate this outfit|yes or no|yay or nay|in or out)\b",
        regex=True,
        na=False,
    )

    interaction_soft_combo = (
        (
            cap.str.contains(r"\b(?:pick|choose|describe|tag)\b", regex=True, na=False)
            & cap.str.contains(
                r"\b(?:favourite|favorite|fav|fave|look|style|one|emoji|fit|bag|winner)\b",
                regex=True,
                na=False,
            )
        )
        |
        (
            cap.str.contains(
                r"\b(?:thoughts|obsessed|favorite|favourite|who'?s with us|which one'?s calling your name)\b",
                regex=True,
                na=False,
            )
            & cap_raw.str.contains(r"\?", regex=True, na=False)
        )
    )

    interaction_extra = (
        interaction_phrase_direct
        | interaction_question_combo
        | interaction_vote_combo
        | interaction_number_choice
        | interaction_soft_combo
    )

    df["content_community_interaction"] = (
        df["content_community_interaction"].eq(1) | interaction_extra
    ).astype(int)

    sustainability_extra = cap.str.contains(
        r"\b(?:better cotton|bci|join life|conscious choice|traceability|traceable|"
        r"re-nylon|econyl|regenerative|regenerative agriculture|"
        r"global recycled standard|organic content standard|responsible wool standard|"
        r"responsible down standard|recycled fibers?|recycled fabric|recycled textiles?)\b",
        regex=True,
        na=False,
    )

    sustainability_narrative_extra = (
        (
            cap.str.contains(
                r"\b(?:timeless|lasting|long-lasting|durable|enduring|made to last|built to last|designed to last)\b",
                regex=True,
                na=False,
            )
            & cap.str.contains(
                rf"\b(?:{PRODUCT_CONTEXT_RE}|craftsmanship|quality|materials?|fabric|fabrics)\b",
                regex=True,
                na=False,
            )
        )
        |
        (
            cap.str.contains(r"\b(?:care|repair|preserve|restore|reuse)\b", regex=True, na=False)
            & cap.str.contains(
                rf"\b(?:product|garment|piece|pieces|materials?|fabric|fabrics)\b",
                regex=True,
                na=False,
            )
        )
        |
        (
            cap.str.contains(
                r"\b(?:responsible|better|improved|lower impact|reduced impact)\b",
                regex=True,
                na=False,
            )
            & cap.str.contains(
                r"\b(?:materials?|sourcing|cotton|wool|down|leather|fabric|fabrics|production)\b",
                regex=True,
                na=False,
            )
        )
    )

    df["content_sustainability_responsibility"] = (
        df["content_sustainability_responsibility"].eq(1)
        | sustainability_extra
        | sustainability_narrative_extra
    ).astype(int)

    df.loc[no_real_caption, content_cols] = 0

    low_info_caption = (
        cap.str.len().lt(12)
        & ~cap.str.contains(rf"\b(?:{PROMO_STRONG_RE}|{EVENT_RE}|{EXCLUSIVE_CONTEXT_RE}|{COLLAB_CONTEXT_RE})\b", regex=True, na=False)
        & ~cap_raw.str.contains(_URL_RE, regex=True, na=False)
        & ~cap_raw.str.contains(r"#\w+", regex=True, na=False)
        & ~cap_raw.str.contains(r"@\w+", regex=True, na=False)
    )

    df.loc[low_info_caption, content_cols] = 0 

    def _pick_primary(row) -> str:
        row_sum = sum(int(row.get(c, 0)) for c in content_cols)
        if row_sum == 0:
            return "n.D."
        for k in CONTENT_PRIORITY:
            if int(row.get(k, 0)) == 1:
                return k
        return "n.D."

    df["content_primary"] = df.apply(_pick_primary, axis=1)

    return df


def add_vertical_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cap = _normalize_caption_for_content(
        df.get("caption", pd.Series([""] * len(df), index=df.index))
    )

    df["vertical_beauty"] = cap.str.contains(
        VERTICAL_PATTERNS["vertical_beauty"],
        na=False,
    ).astype(int)
    df["vertical_jewelry_watches"] = cap.str.contains(
        VERTICAL_PATTERNS["vertical_jewelry_watches"],
        na=False,
    ).astype(int)
    df["vertical_accessories"] = cap.str.contains(
        VERTICAL_PATTERNS["vertical_accessories"],
        na=False,
    ).astype(int)
    df["vertical_home"] = cap.str.contains(
        VERTICAL_PATTERNS["vertical_home"],
        na=False,
    ).astype(int)
    df["vertical_fashion"] = cap.str.contains(
        VERTICAL_PATTERNS["vertical_fashion"],
        na=False,
    ).astype(int)

    return df


def add_crosspost_flags(
    df: pd.DataFrame,
    cfg: PrepConfig,
    window_hours: int = 48,
    min_caption_chars: int = 30,
) -> pd.DataFrame:
    df = df.copy()
    if "timestamp" not in df.columns:
        return df

    cap_norm = _normalize_caption_for_match(df["caption"])
    cap_norm = cap_norm.where(cap_norm.str.len() >= min_caption_chars, "")

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize(
            cfg.timezone,
            nonexistent="shift_forward",
            ambiguous="NaT",
        )
    else:
        ts = ts.dt.tz_convert(cfg.timezone)

    bucket_hours = 6
    if window_hours <= 12:
        bucket_hours = 1
    elif window_hours <= 24:
        bucket_hours = 3

    bucket = ts.dt.floor(f"{bucket_hours}h").astype(str)

    df["crosspost_key"] = (
        df["brand"].fillna("").astype(str).str.strip()
        + "||" + bucket.fillna("")
        + "||" + cap_norm.fillna("")
    )

    df.loc[cap_norm.eq(""), "crosspost_key"] = ""

    non_empty = df["crosspost_key"].ne("")
    df["crosspost_group_id"] = np.nan
    df.loc[non_empty, "crosspost_group_id"] = (
        df.loc[non_empty, "crosspost_key"].astype("category").cat.codes
    )
    df["crosspost_group_id"] = pd.to_numeric(df["crosspost_group_id"], errors="coerce")

    counts = df.loc[non_empty, "crosspost_key"].value_counts()
    dup_keys = set(counts[counts >= 2].index)

    df["is_crosspost"] = 0
    df.loc[non_empty & df["crosspost_key"].isin(dup_keys), "is_crosspost"] = 1

    return df


# =========================================================
# 14) FINAL CLEAN + EXPORT
# =========================================================

def add_features(df: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    df = df.copy()

    df["brand"] = df["brand"].astype(str).map(normalize_brand_name)
    df["segment"] = df["brand"].map(SEGMENT_MAP).fillna("n.D.")

    start = pd.Timestamp(cfg.analysis_start, tz=cfg.timezone)
    end = (
        pd.Timestamp(cfg.analysis_end, tz=cfg.timezone)
        + pd.Timedelta(days=1)
        - pd.Timedelta(microseconds=1)
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df[df["timestamp"].notna()].copy()

    if getattr(df["timestamp"].dt, "tz", None) is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(
            cfg.timezone,
            nonexistent="shift_forward",
            ambiguous="NaT",
        )
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert(cfg.timezone)

    df = df[df["timestamp"].between(start, end, inclusive="both")].copy()

    df["timestamp_excel"] = df["timestamp"].dt.tz_convert(cfg.timezone).dt.tz_localize(None)
    df["month"] = df["timestamp"].dt.tz_convert(cfg.timezone).dt.to_period("M").astype(str)
    df["weekday"] = df["timestamp"].dt.tz_convert(cfg.timezone).dt.day_name()
    df["time"] = df["timestamp"].dt.tz_convert(cfg.timezone).dt.strftime("%H:%M:%S")

    df["caption"] = make_excel_safe_text(
        df.get("caption", pd.Series([""] * len(df), index=df.index))
    )
    caption_series = df["caption"].fillna("").astype(str)

    emoji_hits = caption_series.str.findall(_EMOJI_RE)
    base_emoji_count = emoji_hits.apply(lambda lst: sum(len(x) for x in lst)).astype(int)

    ig_multi_q_count = pd.Series(0, index=df.index, dtype="int64")
    ig_mask = df["platform"].eq("Instagram")
    ig_multi_q_count.loc[ig_mask] = (
        caption_series.loc[ig_mask].str.count(r"\?{2,}").fillna(0).astype(int)
    )

    df["num_emojis"] = base_emoji_count + ig_multi_q_count
    df["has_emoji"] = df["num_emojis"].gt(0).astype(int)

    df["caption_length"] = df["caption"].fillna("").astype(str).str.len()

    hashtags = df["caption"].fillna("").astype(str).str.findall(_HASHTAG_RE)
    df["num_hashtags"] = hashtags.apply(len).astype(int)
    df["has_hashtag"] = df["num_hashtags"].gt(0).astype(int)

    df["has_url"] = df["caption"].fillna("").astype(str).str.contains(_URL_RE, regex=True).astype(int)

    mentions = df["caption"].fillna("").astype(str).str.findall(_MENTION_RE)
    df["num_mentions"] = mentions.apply(len).astype(int)
    df["mentions"] = df["num_mentions"].gt(0).astype(int)

    for c in ["likes", "comments", "shares", "saves", "views", "followers"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    followers = df["followers"].replace({0: np.nan})
    views = df["views"].replace({0: np.nan})

    df["engagement_rate_all"] = (
        df["likes"].fillna(0) + df["comments"].fillna(0)
    ) / followers

    ig_rate = (df["likes"].fillna(0) + df["comments"].fillna(0)) / followers
    fb_rate = (
        df["likes"].fillna(0)
        + df["comments"].fillna(0)
        + df["shares"].fillna(0)
    ) / followers

    tt_num = (
        df["likes"].fillna(0)
        + df["comments"].fillna(0)
        + df["saves"].fillna(0)
    )
    tt_rate_views = tt_num / views
    tt_rate_follow = tt_num / followers
    tt_rate = tt_rate_views.where(~tt_rate_views.isna(), tt_rate_follow)

    df["engagement_rate_platform_specific"] = np.nan
    df.loc[df["platform"].eq("Instagram"), "engagement_rate_platform_specific"] = ig_rate[df["platform"].eq("Instagram")]
    df.loc[df["platform"].eq("Facebook"), "engagement_rate_platform_specific"] = fb_rate[df["platform"].eq("Facebook")]
    df.loc[df["platform"].eq("TikTok"), "engagement_rate_platform_specific"] = tt_rate[df["platform"].eq("TikTok")]

    for c in [
        "segment",
        "platform",
        "brand",
        "post_id",
        "caption",
        "media_type",
        "media_url",
        "month",
        "weekday",
        "time",
    ]:
        if c in df.columns:
            df[c] = make_excel_safe_text(df[c])

    df = add_crosspost_flags(df, cfg, window_hours=48, min_caption_chars=30)
    df = add_vertical_categories(df)
    df = add_content_categories(df)

    return df


def clean_dedup_and_export(df_in: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    df = df_in.copy()

    for c in [
        "platform",
        "post_id",
        "brand",
        "timestamp",
        "caption",
        "media_type",
        "media_url",
        "likes",
        "comments",
        "shares",
        "saves",
        "views",
        "followers",
    ]:
        if c not in df.columns:
            df[c] = np.nan

    df["platform"] = df["platform"].fillna("").astype(str).str.strip()
    df["post_id"] = df["post_id"].fillna("").astype(str).str.strip()
    df["brand"] = df["brand"].fillna("").astype(str).map(normalize_brand_name)

    df = df[~df["brand"].map(is_excluded_brand)].copy()
    df = df[df["platform"].str.len() > 0].copy()
    df = df[df["post_id"].str.len() > 0].copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df[df["timestamp"].notna()].copy()

    before = len(df)
    df = df.drop_duplicates(subset=["platform", "post_id"], keep="first").copy()
    print(f"[DEDUP] Removed {before - len(df)} technical duplicates using (platform, post_id).")

    df = add_features(df, cfg)

    print("\n[QC] Crosspost-Verteilung:")
    print(df["is_crosspost"].value_counts(dropna=False))
    print(df["is_crosspost"].mean())
    print("\n[QC] Crossposts nach Plattform:")
    print(df.groupby("platform")["is_crosspost"].mean().sort_values(ascending=False))
    print("\n[QC] Crossposts nach Segment:")
    print(df.groupby("segment")["is_crosspost"].mean().sort_values(ascending=False))
    print("\n[QC] Crossposts nach Brand:")
    print(df.groupby("brand")["is_crosspost"].mean().sort_values(ascending=False))
    cp = df[df["is_crosspost"] == 1].copy()
    if "crosspost_group_id" in df.columns:
        print("\n[QC] Beispielhafte Crosspost-Gruppen mit Plattformen:")
        print(
            cp.groupby("crosspost_group_id")["platform"]
            .unique()
            .head(30)
        )


    content_cols = [
        "content_product_promo",
        "content_lifestyle_experience",
        "content_brand_identity_heritage",
        "content_exclusivity_scarcity",
        "content_community_interaction",
        "content_event_runway",
        "content_collaboration",
        "content_sustainability_responsibility",
    ]

    nd_count = int((df[content_cols].sum(axis=1) == 0).sum())
    print(f"[QC] n.D. count (content_primary='n.D.'): {nd_count} of {len(df)}")
    print("\n[QC] Number of content categories per post:")
    print(df[content_cols].sum(axis=1).value_counts().sort_index())
    print(df["content_primary"].value_counts(dropna=False))

    nd_df = df[df["content_primary"].eq("n.D.")][["brand", "platform", "caption"]]
    print(nd_df.sample(min(100, len(nd_df)), random_state=42))
    print("\n[QC] n.D. captions sorted by length:")
    print(
        nd_df.assign(caption_len=nd_df["caption"].fillna("").astype(str).str.len())
            .sort_values("caption_len")[["brand", "platform", "caption_len", "caption"]]
            .head(150)
)
    
    print("\n[QC] SHORT CAPTIONS (<=15 chars):")

    short_df = df[
        df["caption"].fillna("").astype(str).str.len() <= 15
    ][["brand", "platform", "caption", "content_primary"]].copy()

    print(short_df.sample(min(150, len(short_df)), random_state=42))

    print(
        df[
            [
                "content_product_promo",
                "content_lifestyle_experience",
                "content_brand_identity_heritage",
                "content_exclusivity_scarcity",
                "content_event_runway",
                "content_collaboration",
                "content_community_interaction",
                "content_sustainability_responsibility",
            ]
        ].sum()
    )

    out = df.copy()
    for c in FINAL_COLS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[FINAL_COLS].copy()

    print(out["content_primary"].value_counts(dropna=False))
    nd_out = out[out["content_primary"].eq("n.D.")][["brand", "platform", "caption"]]
    print(nd_out.sample(min(100, len(nd_out)), random_state=42))

    ensure_dir(cfg.out_master_csv)
    out.to_csv(
        cfg.out_master_csv,
        index=False,
        encoding="utf-8-sig",
        sep=cfg.out_csv_sep,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
        lineterminator="\r\n",
    )
    print(f"[SAVE] CSV saved to: {cfg.out_master_csv}")

    if cfg.out_master_xlsx:
        ensure_dir(cfg.out_master_xlsx)
        with pd.ExcelWriter(cfg.out_master_xlsx, engine="openpyxl") as w:
            out.to_excel(w, index=False, sheet_name="data")
        print(f"[SAVE] XLSX saved to: {cfg.out_master_xlsx}")

    print(
        f"[INFO] Rows OUT: {len(out):,} | Brands: {out['brand'].nunique()} | Platforms: {out['platform'].nunique()}"
    )
    print("[INFO] Platform counts (OUT):", out["platform"].value_counts(dropna=False).to_dict())
    print("[INFO] Segment counts (OUT):", out["segment"].value_counts(dropna=False).to_dict())
    print(out["content_primary"].value_counts(dropna=False))
    print(
        out[
            [
                "vertical_fashion",
                "vertical_beauty",
                "vertical_jewelry_watches",
                "vertical_accessories",
                "vertical_home",
            ]
        ].sum()
    )
    print(
        out[out["content_primary"].eq("n.D.")][["brand", "platform", "caption"]].head(100)
    )

    return out


def run_data_preparation(cfg: PrepConfig) -> pd.DataFrame:
    ig = load_instagram(cfg)
    fb = load_facebook(cfg)
    tt = load_tiktok(cfg)

    df_in = pd.concat([ig, fb, tt], ignore_index=True)
    df_out = clean_dedup_and_export(df_in, cfg)
    print("[DEBUG] CONTENT FUNCTION LINE ACTIVE")
    return df_out


if __name__ == "__main__":
    cfg = PrepConfig(
        instagram_csv=Path(r"C:\Users\paolo\Project_MA\ig-graph\Instagram_Data\instagram_posts_2024plus.csv"),
        facebook_dir=Path(r"C:\Users\paolo\Project_MA\ig-graph\Facebook_Data"),
        facebook_pages_dir=Path(r"C:\Users\paolo\Project_MA\ig-graph\Facebook_Data_Pages"),
        tiktok_dir=Path(r"C:\Users\paolo\Project_MA\ig-graph\TikTok_Data"),
        out_master_csv=Path(r"C:\Users\paolo\Project_MA\ig-graph\prepared\prepared_master_dataset_final.csv"),
        out_master_xlsx=Path(r"C:\Users\paolo\Project_MA\ig-graph\prepared\prepared_master_dataset_final.xlsx"),
        repaired_dir=Path(r"C:\Users\paolo\Project_MA\ig-graph\repaired_raw"),
        timezone="Europe/Zurich",
        date_dayfirst=True,
        csv_sep=",",
        csv_encoding="utf-8",
        out_csv_sep=";",
        analysis_start="2024-06-01",
        analysis_end="2025-05-30",
    )

    run_data_preparation(cfg)