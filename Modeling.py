from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================
# 0) CONFIG
# =========================================================

@dataclass
class ModelConfig:
    input_csv: Path
    output_dir: Path = Path("modeling_output")
    csv_sep: str = ";"
    csv_encoding: str = "utf-8-sig"
    epsilon: float = 1e-6


# =========================================================
# 1) UTILITIES
# =========================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_prepared_data(
    path: Path,
    sep: str = ";",
    encoding: str = "utf-8-sig",
) -> pd.DataFrame:
    df = pd.read_csv(path, sep=sep, encoding=encoding)
    df.columns = [str(c).strip() for c in df.columns]
    return df

def unique_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out

def safe_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def drop_constant_columns(df: pd.DataFrame, features: List[str]) -> List[str]:
    valid_features = []

    for col in features:
        if col not in df.columns:
            continue

        col_data = df[col]

        # Falls wegen doppelter Spaltennamen ein DataFrame zurückkommt:
        if isinstance(col_data, pd.DataFrame):
            if col_data.shape[1] == 0:
                continue
            col_data = col_data.iloc[:, 0]

        s = pd.to_numeric(col_data, errors="coerce")

        if s.notna().sum() == 0:
            continue

        if s.nunique(dropna=True) <= 1:
            continue

        valid_features.append(col)

    return unique_preserve_order(valid_features)

def report_dropped_constant_columns(df: pd.DataFrame, features: List[str], model_name: str) -> List[str]:
    kept = drop_constant_columns(df, features)
    dropped = [f for f in features if f not in kept]

    if dropped:
        print(f"[INFO] {model_name}: dropped constant / non-varying columns:")
        for col in dropped:
            print(f"   - {col}")

    return kept

def add_time_controls(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "timestamp_excel" in df.columns:
        dt = pd.to_datetime(df["timestamp_excel"], errors="coerce")
    else:
        dt = pd.Series(pd.NaT, index=df.index)

    df["date"] = dt.dt.date
    df["year"] = dt.dt.year
    df["month_num"] = dt.dt.month
    df["hour"] = dt.dt.hour

    weekday_map = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6,
    }

    weekday_series = df.get("weekday", pd.Series(index=df.index, dtype="object"))
    df["weekday_num"] = weekday_series.map(weekday_map)
    df["is_weekend"] = df["weekday_num"].isin([5, 6]).astype(int)

    return df


def safe_group_mean(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    tmp = df[[group_col, target_col]].copy()
    tmp = tmp.dropna()

    if tmp.empty:
        return pd.DataFrame()

    return (
        tmp.groupby(group_col)[target_col]
        .agg(["count", "mean", "median", "std"])
        .sort_values("mean", ascending=False)
        .reset_index()
    )
def apply_thesis_plot_style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#b0b0b0")
    ax.tick_params(axis="both", labelsize=10)

# =========================================================
# 2) DEPENDENT VARIABLE
# =========================================================

def build_engagement_variables(df: pd.DataFrame, epsilon: float = 1e-6) -> pd.DataFrame:
    df = df.copy()

    df = safe_numeric(
        df,
        [
            "likes",
            "comments",
            "shares",
            "saves",
            "views",
            "followers",
        ],
    )

    for col in ["likes", "comments", "shares", "saves"]:
        df[col] = df[col].fillna(0)

    df["engagement_total"] = (
        df["likes"] + df["comments"] + df["shares"] + df["saves"]
    )

    followers_nonzero = df["followers"].replace({0: np.nan})
    views_nonzero = df["views"].replace({0: np.nan})

    # Allgemeine Zusatzmetrik auf Follower-Basis
    df["engagement_rate_general_followers"] = (
        df["likes"].fillna(0)
        + df["comments"].fillna(0)
        + df["shares"].fillna(0)
        + df["saves"].fillna(0)
    ) / followers_nonzero

    df["log_engagement_rate_general_followers"] = np.log(
        df["engagement_rate_general_followers"] + epsilon
    )

    # Hauptmetrik fürs Modell
    df["engagement_rate_model"] = np.nan

    mask_ig = df["platform"].eq("Instagram")
    mask_fb = df["platform"].eq("Facebook")
    mask_tt = df["platform"].eq("TikTok")

    # Instagram: (likes + comments) / followers
    df.loc[mask_ig, "engagement_rate_model"] = (
        (df.loc[mask_ig, "likes"] + df.loc[mask_ig, "comments"])
        / followers_nonzero.loc[mask_ig]
    )

    # Facebook: (likes + comments + shares) / followers
    df.loc[mask_fb, "engagement_rate_model"] = (
        (
            df.loc[mask_fb, "likes"]
            + df.loc[mask_fb, "comments"]
            + df.loc[mask_fb, "shares"]
        )
        / followers_nonzero.loc[mask_fb]
    )

    # TikTok: (likes + comments + saves) / views
    df.loc[mask_tt, "engagement_rate_model"] = (
        (
            df.loc[mask_tt, "likes"]
            + df.loc[mask_tt, "comments"]
            + df.loc[mask_tt, "saves"]
        )
        / views_nonzero.loc[mask_tt]
    )

    df["log_engagement_rate"] = np.log(df["engagement_rate_model"] + epsilon)

    return df


# =========================================================
# 3) MODEL DATA PREPARATION
# =========================================================

def prepare_model_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_numeric = [
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "num_emojis",
        "has_url",
        "has_hashtag",
        "has_emoji",
        "likes",
        "comments",
        "shares",
        "saves",
        "views",
        "followers",
        "engagement_total",
        "engagement_rate_model",
        "log_engagement_rate",
        "engagement_rate_general_followers",
        "log_engagement_rate_general_followers",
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
    ]
    df = safe_numeric(df, required_numeric)

    if "is_crosspost" not in df.columns:
        df["is_crosspost"] = np.nan
    df["is_crosspost"] = pd.to_numeric(df["is_crosspost"], errors="coerce").fillna(0)

    df = add_time_controls(df)

    if "media_type" in df.columns:
        media_dummies = pd.get_dummies(df["media_type"], prefix="media_type", dtype=int)
        df = pd.concat([df, media_dummies], axis=1)

    if "platform" in df.columns:
        platform_dummies = pd.get_dummies(df["platform"], prefix="platform", dtype=int)
        df = pd.concat([df, platform_dummies], axis=1)

    if "segment" in df.columns:
        segment_dummies = pd.get_dummies(df["segment"], prefix="segment", dtype=int)
        df = pd.concat([df, segment_dummies], axis=1)

            # =====================================================
    # Primary Content Dummies
    # =====================================================
    if "content_primary" in df.columns:
        df["content_primary"] = df["content_primary"].fillna("n.D.").astype(str).str.strip()

        primary_map = {
            "content_product_promo": "primary_product_promo",
            "content_lifestyle_experience": "primary_lifestyle_experience",
            "content_brand_identity_heritage": "primary_brand_identity_heritage",
            "content_exclusivity_scarcity": "primary_exclusivity_scarcity",
            "content_event_runway": "primary_event_runway",
            "content_collaboration": "primary_collaboration",
            "content_community_interaction": "primary_community_interaction",
            "content_sustainability_responsibility": "primary_sustainability_responsibility",
            "n.D.": "primary_nd",
        }

        for source_value, new_col in primary_map.items():
            df[new_col] = (df["content_primary"] == source_value).astype(int)

    # Interaktionen
    if "media_type_video" in df.columns and "platform_Facebook" in df.columns:
        df["video_x_facebook"] = df["media_type_video"] * df["platform_Facebook"]

    if "media_type_carousel" in df.columns and "platform_Facebook" in df.columns:
        df["carousel_x_facebook"] = df["media_type_carousel"] * df["platform_Facebook"]

    if "segment_Luxus" in df.columns and "content_product_promo" in df.columns:
        df["promo_x_luxus"] = df["content_product_promo"] * df["segment_Luxus"]

    if "segment_Premium" in df.columns and "content_product_promo" in df.columns:
        df["promo_x_premium"] = df["content_product_promo"] * df["segment_Premium"]

    if "segment_Luxus" in df.columns:
        df["hashtags_x_luxus"] = df["num_hashtags"] * df["segment_Luxus"]
        df["caption_length_x_luxus"] = df["caption_length"] * df["segment_Luxus"]
        df["emojis_x_luxus"] = df["num_emojis"] * df["segment_Luxus"]
        df["url_x_luxus"] = df["has_url"] * df["segment_Luxus"]

    if "segment_Premium" in df.columns:
        df["hashtags_x_premium"] = df["num_hashtags"] * df["segment_Premium"]
        df["caption_length_x_premium"] = df["caption_length"] * df["segment_Premium"]
        df["emojis_x_premium"] = df["num_emojis"] * df["segment_Premium"]
        df["url_x_premium"] = df["has_url"] * df["segment_Premium"]

            # =====================================================
    # Primary Content x Segment Interactions
    # =====================================================
    primary_vars = [
        "primary_product_promo",
        "primary_lifestyle_experience",
        "primary_brand_identity_heritage",
        "primary_exclusivity_scarcity",
        "primary_event_runway",
        "primary_collaboration",
        "primary_community_interaction",
        "primary_sustainability_responsibility",
    ]

    for pvar in primary_vars:
        if pvar in df.columns and "segment_Premium" in df.columns:
            df[f"{pvar}_x_premium"] = df[pvar] * df["segment_Premium"]
        if pvar in df.columns and "segment_Luxus" in df.columns:
            df[f"{pvar}_x_luxus"] = df[pvar] * df["segment_Luxus"]

    # =====================================================
    # Primary Content x Fashion Interaction
    # =====================================================
    for pvar in primary_vars:
        if pvar in df.columns and "vertical_fashion" in df.columns:
            df[f"{pvar}_x_fashion"] = df[pvar] * df["vertical_fashion"]

    # =====================================================
    # Primary Content x Segment x Fashion
    # =====================================================
    for pvar in primary_vars:
        if pvar in df.columns and "segment_Premium" in df.columns and "vertical_fashion" in df.columns:
            df[f"{pvar}_x_premium_x_fashion"] = (
                df[pvar] * df["segment_Premium"] * df["vertical_fashion"]
            )
        if pvar in df.columns and "segment_Luxus" in df.columns and "vertical_fashion" in df.columns:
            df[f"{pvar}_x_luxus_x_fashion"] = (
                df[pvar] * df["segment_Luxus"] * df["vertical_fashion"]
            )

    fill_zero_cols = [
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "num_emojis",
        "has_url",
        "has_hashtag",
        "has_emoji",
        "is_weekend",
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
        "is_crosspost",
    ]

    for col in fill_zero_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def filter_model_sample(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["engagement_rate_model"].notna()].copy()
    df = df[np.isfinite(df["engagement_rate_model"])].copy()
    df = df[df["log_engagement_rate"].notna()].copy()
    df = df[np.isfinite(df["log_engagement_rate"])].copy()
    return df

def filter_fashion_only(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "vertical_fashion" not in df.columns:
        return df
    return df[df["vertical_fashion"] == 1].copy()

# =========================================================
# 4) DESCRIPTIVE ANALYSIS
# =========================================================

def run_h1_descriptive_analysis(df: pd.DataFrame, output_dir: Path) -> None:
    """
    H1: Segmentspezifische Unterschiede in der Content-Gestaltung
    unter Berücksichtigung von Plattformunterschieden.
    """
    h1_dir = output_dir / "h1_descriptives"
    ensure_dir(h1_dir)

    df = df.copy()

    if "timestamp_excel" in df.columns:
        dt = pd.to_datetime(df["timestamp_excel"], errors="coerce")
        df["date"] = dt.dt.date
        df["month_period"] = dt.dt.to_period("M").astype(str)
    else:
        df["date"] = pd.NaT
        df["month_period"] = np.nan

    content_cols = [
        "content_product_promo",
        "content_lifestyle_experience",
        "content_brand_identity_heritage",
        "content_exclusivity_scarcity",
        "content_event_runway",
        "content_collaboration",
        "content_community_interaction",
        "content_sustainability_responsibility",
    ]
    content_cols = [c for c in content_cols if c in df.columns]

    vertical_cols = [
        "vertical_fashion",
        "vertical_beauty",
        "vertical_jewelry_watches",
        "vertical_accessories",
        "vertical_home",
    ]
    vertical_cols = [c for c in vertical_cols if c in df.columns]

    caption_cols = [
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "num_emojis",
        "has_url",
        "has_hashtag",
        "has_emoji",
        "is_crosspost",
    ]
    caption_cols = [c for c in caption_cols if c in df.columns]

    # Plattformverteilung
    if "segment" in df.columns and "platform" in df.columns:
        platform_share = pd.crosstab(df["segment"], df["platform"], normalize="index").round(4)
        platform_share.to_csv(h1_dir / "h1_platform_share_by_segment.csv", sep=";", encoding="utf-8-sig")

        platform_count = pd.crosstab(df["segment"], df["platform"])
        platform_count.to_csv(h1_dir / "h1_platform_count_by_segment.csv", sep=";", encoding="utf-8-sig")

    # Postingvolumen
    if "segment" in df.columns:
        posting_volume_segment = (
            df.groupby("segment").size().reset_index(name="n_posts").sort_values("n_posts", ascending=False)
        )
        posting_volume_segment.to_csv(
            h1_dir / "h1_posting_volume_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "segment" in df.columns and "platform" in df.columns:
        posting_volume_segment_platform = (
            df.groupby(["segment", "platform"]).size().reset_index(name="n_posts")
            .sort_values(["segment", "n_posts"], ascending=[True, False])
        )
        posting_volume_segment_platform.to_csv(
            h1_dir / "h1_posting_volume_by_segment_platform.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "brand" in df.columns and "segment" in df.columns:
        posting_volume_brand = (
            df.groupby(["segment", "brand"]).size().reset_index(name="n_posts")
            .sort_values(["segment", "n_posts"], ascending=[True, False])
        )
        posting_volume_brand.to_csv(
            h1_dir / "h1_posting_volume_by_brand_within_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    # Postingfrequenz
    if "date" in df.columns and df["date"].notna().any():
        posting_per_day_segment = df.groupby(["segment", "date"]).size().reset_index(name="n_posts")
        posting_per_day_segment.to_csv(
            h1_dir / "h1_posts_per_day_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

        posting_freq_segment = (
            posting_per_day_segment.groupby("segment")["n_posts"]
            .agg(["mean", "median", "std", "max", "count"])
            .round(4)
            .reset_index()
        )
        posting_freq_segment.to_csv(
            h1_dir / "h1_posting_frequency_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

        if "platform" in df.columns:
            posting_per_day_segment_platform = (
                df.groupby(["segment", "platform", "date"]).size().reset_index(name="n_posts")
            )
            posting_per_day_segment_platform.to_csv(
                h1_dir / "h1_posts_per_day_by_segment_platform.csv",
                index=False,
                sep=";",
                encoding="utf-8-sig",
            )

            posting_freq_segment_platform = (
                posting_per_day_segment_platform.groupby(["segment", "platform"])["n_posts"]
                .agg(["mean", "median", "std", "max", "count"])
                .round(4)
                .reset_index()
            )
            posting_freq_segment_platform.to_csv(
                h1_dir / "h1_posting_frequency_by_segment_platform.csv",
                index=False,
                sep=";",
                encoding="utf-8-sig",
            )

        if "month_period" in df.columns:
            posting_by_month = (
                df.groupby(["segment", "month_period"]).size().reset_index(name="n_posts")
                .sort_values(["segment", "month_period"])
            )
            posting_by_month.to_csv(
                h1_dir / "h1_posting_by_month_segment.csv",
                index=False,
                sep=";",
                encoding="utf-8-sig",
            )

    # Media Type
    if "segment" in df.columns and "media_type" in df.columns:
        media_share_segment = pd.crosstab(df["segment"], df["media_type"], normalize="index").round(4)
        media_share_segment.to_csv(h1_dir / "h1_media_type_share_by_segment.csv", sep=";", encoding="utf-8-sig")

        media_count_segment = pd.crosstab(df["segment"], df["media_type"])
        media_count_segment.to_csv(h1_dir / "h1_media_type_count_by_segment.csv", sep=";", encoding="utf-8-sig")

        if "platform" in df.columns:
            media_count_segment_platform = (
                df.groupby(["segment", "platform", "media_type"]).size().reset_index(name="n_posts")
            )
            media_count_segment_platform["share_posts"] = (
                media_count_segment_platform["n_posts"]
                / media_count_segment_platform.groupby(["segment", "platform"])["n_posts"].transform("sum")
            ).round(4)

            media_count_segment_platform.to_csv(
                h1_dir / "h1_media_type_by_segment_platform.csv",
                index=False,
                sep=";",
                encoding="utf-8-sig",
            )

    # Caption-Merkmale
    if "segment" in df.columns and caption_cols:
        caption_segment = df.groupby("segment")[caption_cols].agg(["mean", "median", "std"]).round(4)
        caption_segment.to_csv(h1_dir / "h1_caption_features_by_segment.csv", sep=";", encoding="utf-8-sig")

    if "segment" in df.columns and "platform" in df.columns and caption_cols:
        caption_segment_platform = (
            df.groupby(["segment", "platform"])[caption_cols].agg(["mean", "median", "std"]).round(4)
        )
        caption_segment_platform.to_csv(
            h1_dir / "h1_caption_features_by_segment_platform.csv",
            sep=";",
            encoding="utf-8-sig",
        )

    # Content
    if "segment" in df.columns and content_cols:
        rows = []
        for seg, seg_df in df.groupby("segment"):
            for col in content_cols:
                rows.append({
                    "segment": seg,
                    "variable": col,
                    "share_posts": seg_df[col].mean(),
                    "n_posts": int(seg_df[col].sum()),
                    "total_posts_segment": len(seg_df),
                })
        pd.DataFrame(rows).sort_values(
            ["segment", "share_posts"], ascending=[True, False]
        ).to_csv(
            h1_dir / "h1_content_category_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "segment" in df.columns and "platform" in df.columns and content_cols:
        rows = []
        for (seg, plat), sub_df in df.groupby(["segment", "platform"]):
            for col in content_cols:
                rows.append({
                    "segment": seg,
                    "platform": plat,
                    "variable": col,
                    "share_posts": sub_df[col].mean(),
                    "n_posts": int(sub_df[col].sum()),
                    "total_posts_group": len(sub_df),
                })
        pd.DataFrame(rows).sort_values(
            ["segment", "platform", "share_posts"], ascending=[True, True, False]
        ).to_csv(
            h1_dir / "h1_content_category_by_segment_platform.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    # Verticals
    if "segment" in df.columns and vertical_cols:
        rows = []
        for seg, seg_df in df.groupby("segment"):
            for col in vertical_cols:
                rows.append({
                    "segment": seg,
                    "variable": col,
                    "share_posts": seg_df[col].mean(),
                    "n_posts": int(seg_df[col].sum()),
                    "total_posts_segment": len(seg_df),
                })
        pd.DataFrame(rows).sort_values(
            ["segment", "share_posts"], ascending=[True, False]
        ).to_csv(
            h1_dir / "h1_verticals_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "segment" in df.columns and "platform" in df.columns and vertical_cols:
        rows = []
        for (seg, plat), sub_df in df.groupby(["segment", "platform"]):
            for col in vertical_cols:
                rows.append({
                    "segment": seg,
                    "platform": plat,
                    "variable": col,
                    "share_posts": sub_df[col].mean(),
                    "n_posts": int(sub_df[col].sum()),
                    "total_posts_group": len(sub_df),
                })
        pd.DataFrame(rows).sort_values(
            ["segment", "platform", "share_posts"], ascending=[True, True, False]
        ).to_csv(
            h1_dir / "h1_verticals_by_segment_platform.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    # Crossposting
    if "is_crosspost" in df.columns and "segment" in df.columns:
        cp_segment = (
            df.groupby("segment")["is_crosspost"].agg(["mean", "sum", "count"]).round(4).reset_index()
        )
        cp_segment.to_csv(
            h1_dir / "h1_crossposting_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "is_crosspost" in df.columns and "segment" in df.columns and "platform" in df.columns:
        cp_segment_platform = (
            df.groupby(["segment", "platform"])["is_crosspost"].agg(["mean", "sum", "count"]).round(4).reset_index()
        )
        cp_segment_platform.to_csv(
            h1_dir / "h1_crossposting_by_segment_platform.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "is_crosspost" in df.columns and "brand" in df.columns and "segment" in df.columns:
        cp_brand = (
            df.groupby(["segment", "brand"])["is_crosspost"]
            .agg(["mean", "sum", "count"])
            .round(4)
            .reset_index()
            .sort_values(["segment", "mean"], ascending=[True, False])
        )
        cp_brand.to_csv(
            h1_dir / "h1_crossposting_by_brand_within_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    print(f"[H1] Descriptive H1 outputs saved in: {h1_dir.resolve()}")


def run_descriptive_analysis(df: pd.DataFrame, output_dir: Path) -> None:
    descriptive_dir = output_dir / "descriptives"
    ensure_dir(descriptive_dir)

    content_cols = [
        "content_product_promo",
        "content_lifestyle_experience",
        "content_brand_identity_heritage",
        "content_exclusivity_scarcity",
        "content_event_runway",
        "content_collaboration",
        "content_community_interaction",
        "content_sustainability_responsibility",
    ]
    content_cols = [c for c in content_cols if c in df.columns]

    vertical_cols = [
        "vertical_fashion",
        "vertical_beauty",
        "vertical_jewelry_watches",
        "vertical_accessories",
        "vertical_home",
    ]
    vertical_cols = [c for c in vertical_cols if c in df.columns]

    if "platform" in df.columns:
        df["platform"].value_counts(dropna=False).to_csv(
            descriptive_dir / "count_by_platform.csv",
            sep=";",
            encoding="utf-8-sig",
            header=["count"],
        )

    if "segment" in df.columns:
        df["segment"].value_counts(dropna=False).to_csv(
            descriptive_dir / "count_by_segment.csv",
            sep=";",
            encoding="utf-8-sig",
            header=["count"],
        )

    if "brand" in df.columns:
        df["brand"].value_counts(dropna=False).to_csv(
            descriptive_dir / "count_by_brand.csv",
            sep=";",
            encoding="utf-8-sig",
            header=["count"],
        )

    for col in ["segment", "platform", "brand"]:
        if col in df.columns:
            out = safe_group_mean(df, col, "engagement_rate_model")
            if not out.empty:
                out.to_csv(
                    descriptive_dir / f"engagement_by_{col}.csv",
                    index=False,
                    sep=";",
                    encoding="utf-8-sig",
                )

    for col in ["segment", "platform", "brand"]:
        if col in df.columns and "engagement_rate_general_followers" in df.columns:
            out = safe_group_mean(df, col, "engagement_rate_general_followers")
            if not out.empty:
                out.to_csv(
                    descriptive_dir / f"engagement_general_followers_by_{col}.csv",
                    index=False,
                    sep=";",
                    encoding="utf-8-sig",
                )

    if "media_type" in df.columns:
        media_eng = safe_group_mean(df, "media_type", "engagement_rate_model")
        if not media_eng.empty:
            media_eng.to_csv(
                descriptive_dir / "engagement_by_media_type.csv",
                index=False,
                sep=";",
                encoding="utf-8-sig",
            )

    if "segment" in df.columns and "media_type" in df.columns:
        pivot_media = (
            df.groupby(["segment", "media_type"])["engagement_rate_model"]
            .mean()
            .unstack()
            .round(6)
        )
        pivot_media.to_csv(
            descriptive_dir / "engagement_segment_x_media_type.csv",
            sep=";",
            encoding="utf-8-sig",
        )

    if content_cols:
        content_freq = pd.DataFrame({
            "variable": content_cols,
            "share_posts": [df[c].mean() for c in content_cols],
            "mean_engagement": [df.loc[df[c] == 1, "engagement_rate_model"].mean() for c in content_cols],
            "median_engagement": [df.loc[df[c] == 1, "engagement_rate_model"].median() for c in content_cols],
            "n_posts": [int(df[c].sum()) for c in content_cols],
        }).sort_values("mean_engagement", ascending=False)

        content_freq.to_csv(
            descriptive_dir / "content_category_overview.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "segment" in df.columns and content_cols:
        rows = []
        for seg, seg_df in df.groupby("segment"):
            for col in content_cols:
                rows.append({
                    "segment": seg,
                    "variable": col,
                    "share_posts": seg_df[col].mean(),
                    "mean_engagement": seg_df.loc[seg_df[col] == 1, "engagement_rate_model"].mean(),
                    "median_engagement": seg_df.loc[seg_df[col] == 1, "engagement_rate_model"].median(),
                    "n_posts": int(seg_df[col].sum()),
                })
        pd.DataFrame(rows).to_csv(
            descriptive_dir / "content_category_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "platform" in df.columns and content_cols:
        rows = []
        for plat, plat_df in df.groupby("platform"):
            for col in content_cols:
                rows.append({
                    "platform": plat,
                    "variable": col,
                    "share_posts": plat_df[col].mean(),
                    "mean_engagement": plat_df.loc[plat_df[col] == 1, "engagement_rate_model"].mean(),
                    "median_engagement": plat_df.loc[plat_df[col] == 1, "engagement_rate_model"].median(),
                    "n_posts": int(plat_df[col].sum()),
                })
        pd.DataFrame(rows).to_csv(
            descriptive_dir / "content_category_by_platform.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if vertical_cols:
        vertical_freq = pd.DataFrame({
            "variable": vertical_cols,
            "share_posts": [df[c].mean() for c in vertical_cols],
            "mean_engagement": [df.loc[df[c] == 1, "engagement_rate_model"].mean() for c in vertical_cols],
            "median_engagement": [df.loc[df[c] == 1, "engagement_rate_model"].median() for c in vertical_cols],
            "n_posts": [int(df[c].sum()) for c in vertical_cols],
        }).sort_values("mean_engagement", ascending=False)

        vertical_freq.to_csv(
            descriptive_dir / "vertical_overview.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    if "segment" in df.columns and vertical_cols:
        rows = []
        for seg, seg_df in df.groupby("segment"):
            for col in vertical_cols:
                rows.append({
                    "segment": seg,
                    "variable": col,
                    "share_posts": seg_df[col].mean(),
                    "mean_engagement": seg_df.loc[seg_df[col] == 1, "engagement_rate_model"].mean(),
                    "median_engagement": seg_df.loc[seg_df[col] == 1, "engagement_rate_model"].median(),
                    "n_posts": int(seg_df[col].sum()),
                })
        pd.DataFrame(rows).to_csv(
            descriptive_dir / "vertical_by_segment.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

    corr_candidates = [
        "engagement_rate_model",
        "log_engagement_rate",
        "engagement_rate_general_followers",
        "log_engagement_rate_general_followers",
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "num_emojis",
        "has_url",
        "has_hashtag",
        "has_emoji",
        "is_crosspost",
    ]
    corr_candidates += content_cols + vertical_cols
    corr_candidates = [c for c in corr_candidates if c in df.columns]

    if corr_candidates:
        corr = df[corr_candidates].corr(numeric_only=True)
        corr.to_csv(
            descriptive_dir / "correlation_matrix.csv",
            sep=";",
            encoding="utf-8-sig",
        )


# =========================================================
# 5) MULTICOLLINEARITY CHECK
# =========================================================

def calculate_vif(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    features = unique_preserve_order(features)
    features = [f for f in features if f in df.columns]
    features = drop_constant_columns(df, features)

    X = df[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).dropna()

    features_final = drop_constant_columns(X, list(X.columns))
    X = X[features_final]

    if X.empty or X.shape[1] == 0:
        return pd.DataFrame(columns=["variable", "vif"])

    X = sm.add_constant(X, has_constant="add")

    vif_rows = []
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        try:
            vif_value = variance_inflation_factor(X.values, i)
        except Exception:
            vif_value = np.nan

        vif_rows.append({
            "variable": col,
            "vif": vif_value,
        })

    return pd.DataFrame(vif_rows).sort_values("vif", ascending=False)


# =========================================================
# 6) MODEL ESTIMATION
# =========================================================

def run_ols(df: pd.DataFrame, features: List[str], y_col: str = "log_engagement_rate"):
    features = unique_preserve_order(features)
    features = [f for f in features if f in df.columns]
    features = drop_constant_columns(df, features)

    X = df[features].copy()
    y = df[y_col].copy()

    model_df = pd.concat([X, y], axis=1).replace([np.inf, -np.inf], np.nan).dropna()

    X_clean = model_df[features]
    y_clean = model_df[y_col]

    # nach dem Dropna nochmals konstante Variablen prüfen
    features_final = drop_constant_columns(model_df, features)
    X_clean = model_df[features_final]

    X_clean = sm.add_constant(X_clean, has_constant="add")
    model = sm.OLS(y_clean, X_clean).fit(cov_type="HC3")

    return model, model_df


def save_model_summary(model, out_path: Path) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(model.summary().as_text())


def save_coefficients(model, out_path: Path) -> None:
    coef_df = pd.DataFrame({
        "variable": model.params.index,
        "coef": model.params.values,
        "std_err": model.bse.values,
        "t_value": model.tvalues.values,
        "p_value": model.pvalues.values,
    })

    coef_df["approx_percent_effect"] = np.where(
        coef_df["variable"] == "const",
        np.nan,
        (np.exp(coef_df["coef"]) - 1) * 100,
    )

    coef_df.to_csv(out_path, index=False, sep=";", encoding="utf-8-sig")

def export_primary_content_summary(model, output_path: Path) -> None:
    """
    Exportiert die zentralen primären Content-Kategorien des Gesamtmodells.
    Ziel: Was funktioniert segmentübergreifend?
    """
    rows = []
    primary_vars = [
        "primary_product_promo",
        "primary_lifestyle_experience",
        "primary_brand_identity_heritage",
        "primary_exclusivity_scarcity",
        "primary_event_runway",
        "primary_collaboration",
        "primary_community_interaction",
        "primary_sustainability_responsibility",
    ]

    for var in primary_vars:
        if var not in model.params.index:
            continue

        coef = model.params[var]
        se = model.bse[var]
        pval = model.pvalues[var]

        ci_low = coef - 1.96 * se
        ci_high = coef + 1.96 * se

        rows.append({
            "variable": var,
            "coef_log": coef,
            "std_err": se,
            "p_value": pval,
            "effect_pct": (np.exp(coef) - 1) * 100,
            "ci_low_pct": (np.exp(ci_low) - 1) * 100,
            "ci_high_pct": (np.exp(ci_high) - 1) * 100,
        })

    out = pd.DataFrame(rows).sort_values("effect_pct", ascending=False)
    out.to_csv(output_path, index=False, sep=";", encoding="utf-8-sig")
    
    


def combine_marginal_effect_exports(output_dir: Path, marginal_specs: list[tuple[str, str]], suffix: str = "") -> None:
    """
    Fasst alle marginalen Effekte in einer einzigen Tabelle zusammen.
    Ziel: Was ist segmentspezifisch unterschiedlich?
    """
    rows = []

    for pvar, title in marginal_specs:
        filename = f"marginal_{pvar}_by_segment{suffix}.csv"
        path = output_dir / filename

        if not path.exists():
            continue

        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        df["content_variable"] = pvar
        df["content_label"] = title
        rows.append(df)

    if rows:
        out = pd.concat(rows, ignore_index=True)
        out.to_csv(
            output_dir / f"marginal_effects_combined{suffix}.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )    

def create_coefficient_plot(
    coef_path: Path,
    output_path: Path,
    title: str,
    exclude_vars: List[str] | None = None,
    top_n: int | None = None,
) -> None:
    df = pd.read_csv(coef_path, sep=";", encoding="utf-8-sig")

    if exclude_vars is None:
        exclude_vars = ["const"]

    df = df[~df["variable"].isin(exclude_vars)].copy()

    df["ci_low"] = df["coef"] - 1.96 * df["std_err"]
    df["ci_high"] = df["coef"] + 1.96 * df["std_err"]

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["coef", "ci_low", "ci_high"])

    df["abs_coef"] = df["coef"].abs()
    df = df.sort_values("abs_coef", ascending=True)

    if top_n is not None:
        df = df.tail(top_n)

    if df.empty:
        return

    color = "#5f5f5f"

    fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.35)))

    ax.errorbar(
        x=df["coef"],
        y=df["variable"],
        xerr=[df["coef"] - df["ci_low"], df["ci_high"] - df["coef"]],
        fmt="o",
        capsize=3,
        color=color,
        ecolor=color,
        markersize=6,
        elinewidth=1.2,
    )

    ax.axvline(x=0, linestyle="--", linewidth=1, color="#9a9a9a")

    apply_thesis_plot_style(
        ax=ax,
        title=title,
        xlabel="Koeffizient",
        ylabel="Variable",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

# =========================================================
# 6B) MARGINAL EFFECTS PLOTS
# =========================================================

def create_primary_segment_marginal_plot(
    model,
    primary_var: str,
    output_path: Path,
    title: str,
) -> pd.DataFrame:
    params = model.params
    cov = model.cov_params()

    premium_interaction = f"{primary_var}_x_premium"
    luxury_interaction = f"{primary_var}_x_luxus"

    if primary_var not in params.index or primary_var not in cov.index:
        return pd.DataFrame()

    base = params.get(primary_var, np.nan)

    if premium_interaction in params.index and premium_interaction in cov.index:
        prem_int = params.get(premium_interaction, 0.0)
        var_premium = (
            cov.loc[primary_var, primary_var]
            + cov.loc[premium_interaction, premium_interaction]
            + 2 * cov.loc[primary_var, premium_interaction]
        )
    else:
        prem_int = 0.0
        var_premium = cov.loc[primary_var, primary_var]

    if luxury_interaction in params.index and luxury_interaction in cov.index:
        lux_int = params.get(luxury_interaction, 0.0)
        var_luxury = (
            cov.loc[primary_var, primary_var]
            + cov.loc[luxury_interaction, luxury_interaction]
            + 2 * cov.loc[primary_var, luxury_interaction]
        )
    else:
        lux_int = 0.0
        var_luxury = cov.loc[primary_var, primary_var]

    eff_mass = base
    eff_premium = base + prem_int
    eff_luxury = base + lux_int

    var_mass = cov.loc[primary_var, primary_var]

    se_mass = np.sqrt(var_mass)
    se_premium = np.sqrt(var_premium)
    se_luxury = np.sqrt(var_luxury)

    out = pd.DataFrame({
        "segment": ["Massenmarkt", "Premium", "Luxus"],
        "effect_log": [eff_mass, eff_premium, eff_luxury],
        "std_err": [se_mass, se_premium, se_luxury],
    })

    out["ci_low_log"] = out["effect_log"] - 1.96 * out["std_err"]
    out["ci_high_log"] = out["effect_log"] + 1.96 * out["std_err"]

    out["effect_pct"] = (np.exp(out["effect_log"]) - 1) * 100
    out["ci_low_pct"] = (np.exp(out["ci_low_log"]) - 1) * 100
    out["ci_high_pct"] = (np.exp(out["ci_high_log"]) - 1) * 100

    # Reihenfolge oben nach unten: Massenmarkt, Premium, Luxus
    y_positions = [2, 1, 0]
    color = "#5f5f5f"

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    ax.errorbar(
        x=out["effect_pct"],
        y=y_positions,
        xerr=[
            out["effect_pct"] - out["ci_low_pct"],
            out["ci_high_pct"] - out["effect_pct"]
        ],
        fmt="o",
        capsize=4,
        color=color,
        ecolor=color,
        markersize=8,
        elinewidth=1.2,
    )

    ax.axvline(x=0, linestyle="--", linewidth=1, color="#9a9a9a")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(out["segment"])

    # Werte leicht oberhalb / rechts des Punkts
    for x, y, label in zip(out["effect_pct"], y_positions, out["effect_pct"]):
        ax.text(
            x + 1.5,
            y + 0.08,
            f"{label:.1f}%",
            fontsize=10,
            color=color,
            ha="left",
            va="bottom",
        )

    apply_thesis_plot_style(
        ax=ax,
        title=title,
        xlabel="Effekt auf Engagement Rate (%)",
        ylabel="Segment",
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return out

def create_segment_marginal_effect_plot(
    model,
    base_var: str,
    premium_interaction: str,
    luxury_interaction: str,
    output_path: Path,
    title: str,
) -> None:
    params = model.params
    cov = model.cov_params()

    base = params.get(base_var, np.nan)
    prem_int = params.get(premium_interaction, 0.0)
    lux_int = params.get(luxury_interaction, 0.0)

    # Effekte je Segment
    eff_mass = base
    eff_premium = base + prem_int
    eff_luxury = base + lux_int

    # Standardfehler aus Kovarianzmatrix
    var_mass = cov.loc[base_var, base_var]

    var_premium = (
        cov.loc[base_var, base_var]
        + cov.loc[premium_interaction, premium_interaction]
        + 2 * cov.loc[base_var, premium_interaction]
    )

    var_luxury = (
        cov.loc[base_var, base_var]
        + cov.loc[luxury_interaction, luxury_interaction]
        + 2 * cov.loc[base_var, luxury_interaction]
    )

    se_mass = np.sqrt(var_mass)
    se_premium = np.sqrt(var_premium)
    se_luxury = np.sqrt(var_luxury)

    segments = ["Massenmarkt", "Premium", "Luxus"]
    effects = [eff_mass, eff_premium, eff_luxury]
    errors = [1.96 * se_mass, 1.96 * se_premium, 1.96 * se_luxury]

    plt.figure(figsize=(8, 4.8))
    plt.errorbar(
        x=effects,
        y=segments,
        xerr=errors,
        fmt="o",
        capsize=4,
    )
    plt.axvline(x=0, linestyle="--")
    plt.title(title)
    plt.xlabel("Marginaler Effekt auf log(Engagement Rate)")
    plt.ylabel("Segment")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 7) MODEL SPECIFICATIONS
# =========================================================

def get_primary_base_features(df: pd.DataFrame) -> List[str]:
    candidates = [
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "num_emojis",
        "has_url",
        "is_crosspost",
        "is_weekend",
        "vertical_fashion",
        "vertical_beauty",
        "vertical_jewelry_watches",
        "vertical_accessories",
        "vertical_home",
        "primary_product_promo",
        "primary_lifestyle_experience",
        "primary_brand_identity_heritage",
        "primary_exclusivity_scarcity",
        "primary_event_runway",
        "primary_collaboration",
        "primary_community_interaction",
        "primary_sustainability_responsibility",
    ]

    features = [c for c in candidates if c in df.columns]

    for col in df.columns:
        if col.startswith("media_type_") or col.startswith("platform_") or col.startswith("segment_"):
            if col not in features:
                features.append(col)

    drop_if_present = [
        "media_type_image",
        "platform_Instagram",
        "segment_Massenmarkt",
        "primary_nd",
    ]
    features = [f for f in features if f not in drop_if_present]
    return unique_preserve_order(features)


def get_primary_interaction_features(df: pd.DataFrame) -> List[str]:
    features = get_primary_base_features(df)

    interaction_candidates = [
        "primary_product_promo_x_premium",
        "primary_product_promo_x_luxus",
        "primary_lifestyle_experience_x_premium",
        "primary_lifestyle_experience_x_luxus",
        "primary_brand_identity_heritage_x_premium",
        "primary_brand_identity_heritage_x_luxus",
        "primary_exclusivity_scarcity_x_premium",
        "primary_exclusivity_scarcity_x_luxus",
        "primary_event_runway_x_premium",
        "primary_event_runway_x_luxus",
        "primary_collaboration_x_premium",
        "primary_collaboration_x_luxus",
        "primary_community_interaction_x_premium",
        "primary_community_interaction_x_luxus",
        "primary_sustainability_responsibility_x_premium",
        "primary_sustainability_responsibility_x_luxus",
    ]

    for col in interaction_candidates:
        if col in df.columns:
            features.append(col)

    return unique_preserve_order(features)

def get_base_features(df: pd.DataFrame) -> List[str]:
    candidates = [
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "num_emojis",
        "has_url",
        "is_crosspost",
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
        "is_weekend",
    ]

    features = [c for c in candidates if c in df.columns]

    optional_prefixes = ["media_type_", "platform_", "segment_"]

    for col in df.columns:
        if any(col.startswith(prefix) for prefix in optional_prefixes):
            if col not in features:
                features.append(col)

    drop_if_present = [
        "media_type_image",
        "platform_Instagram",
        "segment_Massenmarkt",
    ]
    features = [f for f in features if f not in drop_if_present]
    return unique_preserve_order(features)

def get_contribution_features(df: pd.DataFrame) -> List[str]:
    features = get_primary_interaction_features(df)

    contribution_candidates = [
        "primary_product_promo_x_fashion",
        "primary_lifestyle_experience_x_fashion",
        "primary_brand_identity_heritage_x_fashion",
        "primary_exclusivity_scarcity_x_fashion",
        "primary_event_runway_x_fashion",
        "primary_collaboration_x_fashion",
        "primary_community_interaction_x_fashion",
        "primary_sustainability_responsibility_x_fashion",
        "primary_product_promo_x_premium_x_fashion",
        "primary_product_promo_x_luxus_x_fashion",
        "primary_lifestyle_experience_x_premium_x_fashion",
        "primary_lifestyle_experience_x_luxus_x_fashion",
        "primary_brand_identity_heritage_x_premium_x_fashion",
        "primary_brand_identity_heritage_x_luxus_x_fashion",
        "primary_exclusivity_scarcity_x_premium_x_fashion",
        "primary_exclusivity_scarcity_x_luxus_x_fashion",
    ]

    for col in contribution_candidates:
        if col in df.columns and col not in features:
            features.append(col)

    return unique_preserve_order(features)


def get_interaction_features(df: pd.DataFrame) -> List[str]:
    features = get_base_features(df)
    

    interaction_candidates = [
        "hashtags_x_luxus",
        "caption_length_x_luxus",
        "emojis_x_luxus",
        "url_x_luxus",
        "hashtags_x_premium",
        "caption_length_x_premium",
        "emojis_x_premium",
        "url_x_premium",
        "video_x_facebook",
        "carousel_x_facebook",
        "promo_x_luxus",
        "promo_x_premium",
    ]

    for col in interaction_candidates:
        if col in df.columns:
            features.append(col)

    return unique_preserve_order(features)


# =========================================================
# 8) SEGMENT-SPECIFIC MODELS
# =========================================================

def run_segment_models(df: pd.DataFrame, output_dir: Path) -> None:
    segment_dir = output_dir / "segment_models"
    ensure_dir(segment_dir)

    segments = ["Massenmarkt", "Premium", "Luxus"]

    for seg in segments:
        seg_df = df[df["segment"] == seg].copy()

        if len(seg_df) < 100:
            continue

        features = [
            "caption_length",
            "num_hashtags",
            "num_mentions",
            "num_emojis",
            "has_url",
            "is_crosspost",
            "is_weekend",
            "vertical_fashion",
            "vertical_beauty",
            "vertical_jewelry_watches",
            "vertical_accessories",
            "vertical_home",
            "primary_product_promo",
            "primary_lifestyle_experience",
            "primary_brand_identity_heritage",
            "primary_exclusivity_scarcity",
            "primary_event_runway",
            "primary_collaboration",
            "primary_community_interaction",
            "primary_sustainability_responsibility",
        ]

        for col in seg_df.columns:
            if col.startswith("media_type_") and col != "media_type_image":
                features.append(col)
            if col.startswith("platform_") and col != "platform_Instagram":
                features.append(col)

        features = [f for f in features if f in seg_df.columns]
        features = report_dropped_constant_columns(seg_df, features, f"Segment Model {seg}")

        vif_df = calculate_vif(seg_df, features)
        vif_df.to_csv(
            segment_dir / f"vif_{seg}.csv",
            index=False,
            sep=";",
            encoding="utf-8-sig",
        )

        model, _ = run_ols(seg_df, features)
        save_model_summary(model, segment_dir / f"ols_{seg}_summary.txt")
        save_coefficients(model, segment_dir / f"ols_{seg}_coefficients.csv")

        create_coefficient_plot(
            coef_path=segment_dir / f"ols_{seg}_coefficients.csv",
            output_path=segment_dir / f"coefplot_{seg}.png",
            title=f"Koeffizientenplot – {seg}",
            exclude_vars=["const"],
            top_n=20,
        )

        print(f"\n[SEGMENT MODEL] {seg}")
        print(model.summary())

# =========================================================
# 9) PLOTS
# =========================================================
def plot_weekly_post_volume_by_segment(df: pd.DataFrame, plot_dir: Path) -> None:
    if "date" not in df.columns or "segment" not in df.columns:
        return

    colors = get_greyscale_palette()

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    if df.empty:
        return

    # Wochenstart = Montag
    df["week"] = df["date"].dt.to_period("W-SUN").apply(lambda r: r.start_time)

    weekly = (
        df.groupby(["week", "segment"])
        .size()
        .reset_index(name="n_posts")
    )

    segment_order = ["Massenmarkt", "Premium", "Luxus"]

    fig, ax = plt.subplots(figsize=(11, 5.8))

    for seg in segment_order:
        sub = weekly[weekly["segment"] == seg].sort_values("week")
        if sub.empty:
            continue

        seg_color = colors.get(seg, "#666666")
        mean_val = sub["n_posts"].mean()

        ax.plot(
            sub["week"],
            sub["n_posts"],
            label=seg,
            color=seg_color,
            linewidth=2.0,
        )

        threshold = sub["n_posts"].quantile(0.95)
        peaks = sub[sub["n_posts"] >= threshold]

        ax.scatter(
            peaks["week"],
            peaks["n_posts"],
            color=seg_color,
            s=50,
            edgecolor="black",
            zorder=5,
        )

        ax.axhline(
            y=mean_val,
            color=seg_color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
        )

    last_x = weekly["week"].max()
    min_x = weekly["week"].min()
    ax.set_xlim(min_x, last_x + pd.Timedelta(days=10))

    for seg in segment_order:
        sub = weekly[weekly["segment"] == seg].sort_values("week")
        if sub.empty:
            continue

        seg_color = colors.get(seg, "#666666")
        mean_val = sub["n_posts"].mean()

        ax.text(
            last_x + pd.Timedelta(days=3),
            mean_val,
            f"Ø {mean_val:.0f}",
            fontsize=10,
            color=seg_color,
            ha="left",
            va="center"
        )
                

    apply_thesis_plot_style(
        ax=ax,
        title="Wöchentliches Postingvolumen nach Segment",
        xlabel="Woche",
        ylabel="Anzahl Posts pro Woche",
    )

    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#b0b0b0")

    fig.tight_layout()
    fig.savefig(
        plot_dir / "plot_weekly_post_volume_by_segment.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
def plot_posting_time_series_by_segment_platform(df: pd.DataFrame, plot_dir: Path) -> None:
    if "date" not in df.columns or "segment" not in df.columns or "platform" not in df.columns:
        return

    colors = get_greyscale_palette()
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    if df.empty:
        return

    posting = (
        df.groupby(["segment", "platform", "date"])
        .size()
        .reset_index(name="n_posts")
        .sort_values(["segment", "platform", "date"])
    )

    posting["n_posts_smooth"] = (
        posting.groupby(["segment", "platform"])["n_posts"]
        .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )

    segment_order = ["Luxus", "Massenmarkt", "Premium"]
    platform_order = ["Facebook", "Instagram", "TikTok"]

    ymax = posting["n_posts_smooth"].max()
    ymax = np.ceil(ymax + 1)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, sharey=True)

    for ax, seg in zip(axes, segment_order):
        sub = posting[posting["segment"] == seg].copy()

        for plat in platform_order:
            sub_p = sub[sub["platform"] == plat].copy()
            if sub_p.empty:
                continue

            ax.plot(
                sub_p["date"],
                sub_p["n_posts_smooth"],
                label=plat,
                color=colors.get(plat, "#777777"),
                linewidth=1.8,
            )

        apply_thesis_plot_style(
            ax=ax,
            title=f"Postingfrequenz – {seg}",
            xlabel="",
            ylabel="Posts pro Tag (7-Tage-Durchschnitt)",
        )
        ax.set_ylim(0, ymax)
        ax.legend(frameon=False, ncol=3, loc="upper right")

    axes[-1].set_xlabel("Datum", fontsize=10)

    fig.tight_layout()
    fig.savefig(plot_dir / "plot_posting_time_series_by_segment_platform_greyscale.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_platform_distribution_by_segment_greyscale(df: pd.DataFrame, plot_dir: Path) -> None:
    if "segment" not in df.columns or "platform" not in df.columns:
        return

    colors = get_greyscale_palette()

    ctab = pd.crosstab(df["segment"], df["platform"], normalize="index")

    segment_order = ["Massenmarkt", "Premium", "Luxus"]
    platform_order = ["Instagram", "Facebook", "TikTok"]

    ctab = ctab.reindex(index=segment_order)
    ctab = ctab[[c for c in platform_order if c in ctab.columns]]

    x = np.arange(len(ctab.index))
    width = 0.22

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, plat in enumerate(ctab.columns):
        ax.bar(
            x + (i - 1) * width,
            ctab[plat].values,
            width=width,
            label=plat,
            color=colors.get(plat, "#888888"),
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(ctab.index)

    apply_thesis_plot_style(
        ax=ax,
        title="Plattformverteilung nach Segment",
        xlabel="Segment",
        ylabel="Anteil Posts",
    )

    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper right")

    fig.tight_layout()
    fig.savefig(
        plot_dir / "plot_platform_distribution_by_segment_greyscale.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def get_greyscale_palette():
    return {
        "Luxus": "#2f2f2f",
        "Premium": "#6f6f6f",
        "Massenmarkt": "#a8a8a8",
        "Instagram": "#1f1f1f",
        "Facebook": "#5f5f5f",
        "TikTok": "#bfbfbf",
    }
def plot_verticals_by_segment(df: pd.DataFrame, plot_dir: Path) -> None:
    if "segment" not in df.columns:
        return

    vertical_cols = [
        "vertical_fashion",
        "vertical_beauty",
        "vertical_jewelry_watches",
        "vertical_accessories",
        "vertical_home",
    ]
    vertical_cols = [c for c in vertical_cols if c in df.columns]

    if not vertical_cols:
        return

    colors = get_greyscale_palette()
    segment_order = ["Massenmarkt", "Premium", "Luxus"]

    # Mittelwerte = Anteil Posts je Segment
    df_plot = (
        df.groupby("segment")[vertical_cols]
        .mean()
        .reindex(segment_order)
        .T
    )

    # Schöne Labels
    label_map = {
        "vertical_fashion": "Fashion",
        "vertical_beauty": "Beauty",
        "vertical_jewelry_watches": "Jewelry & Watches",
        "vertical_accessories": "Accessories",
        "vertical_home": "Home",
    }
    df_plot.index = [label_map.get(idx, idx) for idx in df_plot.index]

    # Optional: nach Gesamtanteil sortieren
    df_plot["__sort__"] = df_plot.mean(axis=1)
    df_plot = df_plot.sort_values("__sort__", ascending=False).drop(columns="__sort__")

    x = np.arange(len(df_plot.index))
    width = 0.22

    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    for i, seg in enumerate(segment_order):
        if seg not in df_plot.columns:
            continue

        ax.bar(
            x + (i - 1) * width,
            df_plot[seg].values,
            width=width,
            label=seg,
            color=colors.get(seg, "#888888"),
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot.index, rotation=35, ha="right")

    apply_thesis_plot_style(
        ax=ax,
        title="Verticals nach Segment",
        xlabel="Vertical",
        ylabel="Anteil Posts",
    )

    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#b0b0b0")
    ax.legend(frameon=False, ncol=3, loc="upper right")

    fig.tight_layout()
    fig.savefig(
        plot_dir / "plot_verticals_by_segment.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def plot_content_categories_by_segment_greyscale(df: pd.DataFrame, plot_dir: Path) -> None:
    if "segment" not in df.columns:
        return

    content_cols = [
        "content_product_promo",
        "content_lifestyle_experience",
        "content_brand_identity_heritage",
        "content_exclusivity_scarcity",
        "content_event_runway",
        "content_collaboration",
        "content_community_interaction",
        "content_sustainability_responsibility",
    ]
    content_cols = [c for c in content_cols if c in df.columns]

    if not content_cols:
        return

    colors = get_greyscale_palette()

    df_plot = (
        df.groupby("segment")[content_cols]
        .mean()
        .T
    )

    # Reihenfolge der Segmente fix
    segment_order = ["Massenmarkt", "Premium", "Luxus"]
    df_plot = df_plot[[c for c in segment_order if c in df_plot.columns]]

    # Nach Häufigkeit sortieren (Gesamthäufigkeit über alle Segmente)
    overall_order = df[content_cols].mean().sort_values(ascending=False).index.tolist()
    df_plot = df_plot.reindex(overall_order)

    # Schönere Labels
    label_map = {
        "content_product_promo": "Product Promotion",
        "content_lifestyle_experience": "Lifestyle & Experience",
        "content_brand_identity_heritage": "Brand Identity & Heritage",
        "content_exclusivity_scarcity": "Exclusivity & Scarcity",
        "content_event_runway": "Event & Runway",
        "content_collaboration": "Collaboration",
        "content_community_interaction": "Community Interaction",
        "content_sustainability_responsibility": "Sustainability & Responsibility",
    }
    df_plot.index = [label_map.get(i, i) for i in df_plot.index]

    x = np.arange(len(df_plot.index))
    width = 0.22

    fig, ax = plt.subplots(figsize=(11, 6))

    segment_colors = {
        "Massenmarkt": colors.get("Massenmarkt", "#a8a8a8"),
        "Premium": colors.get("Premium", "#6f6f6f"),
        "Luxus": colors.get("Luxus", "#2f2f2f"),
    }

    for i, seg in enumerate(df_plot.columns):
        ax.bar(
            x + (i - 1) * width,
            df_plot[seg].values,
            width=width,
            label=seg,
            color=segment_colors.get(seg, "#777777"),
            edgecolor="white",
            linewidth=0.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot.index, rotation=35, ha="right")

    apply_thesis_plot_style(
        ax=ax,
        title="Content-Kategorien nach Segment",
        xlabel="Content-Kategorie",
        ylabel="Anteil Posts",
    )

    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#b0b0b0")
    ax.legend(frameon=False, ncol=3, loc="upper right")

    fig.tight_layout()
    fig.savefig(
        plot_dir / "plot_content_categories_by_segment_greyscale.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

def create_plots(df: pd.DataFrame, output_dir: Path) -> None:
    plot_dir = output_dir / "plots"
    ensure_dir(plot_dir)

    df = df.copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Nur thesis-taugliche Graustufen-Plots
    plot_platform_distribution_by_segment_greyscale(df, plot_dir)
    plot_weekly_post_volume_by_segment(df, plot_dir)
    plot_posting_time_series_by_segment_platform(df, plot_dir)
    plot_content_categories_by_segment_greyscale(df, plot_dir)
    plot_verticals_by_segment(df, plot_dir)

    print(f"[PLOTS] Plots gespeichert in: {plot_dir.resolve()}")

# =========================================================
# 10) REPORTING
# =========================================================

def print_basic_checks(df: pd.DataFrame) -> None:
    print("\n[INFO] Modellierungsdatensatz")
    print(f"Fälle: {len(df):,}")

    if "platform" in df.columns:
        print("[INFO] Plattformen:", df["platform"].value_counts(dropna=False).to_dict())

    if "segment" in df.columns:
        print("[INFO] Segmente:", df["segment"].value_counts(dropna=False).to_dict())

    print("\n[INFO] Engagement Rate (modelliert)")
    print(
        df["engagement_rate_model"].describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        )
    )

    print("\n[INFO] Log Engagement Rate")
    print(df["log_engagement_rate"].describe())

    if "engagement_rate_general_followers" in df.columns:
        print("\n[INFO] General Engagement Rate (Follower-basiert)")
        print(
            df["engagement_rate_general_followers"].describe(
                percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
            )
        )


# =========================================================
# 11) MAIN PIPELINE
# =========================================================

def run_modeling(cfg: ModelConfig) -> None:
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.output_dir / "plots")

    print("[STEP] Reading prepared dataset ...")
    df = read_prepared_data(cfg.input_csv, sep=cfg.csv_sep, encoding=cfg.csv_encoding)

    print("[STEP] Building dependent variable ...")
    df = build_engagement_variables(df, epsilon=cfg.epsilon)

    print("[STEP] Preparing model dataset ...")
    df = prepare_model_dataset(df)

    print("[STEP] Filtering valid model sample ...")
    df_model = filter_model_sample(df)
    df_fashion = filter_fashion_only(df_model)

    print_basic_checks(df_model)

    df_model.to_csv(
        cfg.output_dir / "model_ready_dataset.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    df_fashion.to_csv(
        cfg.output_dir / "model_ready_dataset_fashion_only.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    print("\n[STEP] Running descriptive analysis ...")
    run_descriptive_analysis(df_model, cfg.output_dir)

    print("\n[STEP] Running H1 descriptive analysis ...")
    run_h1_descriptive_analysis(df_model, cfg.output_dir)

    print("\n[STEP] Creating plots ...")
    create_plots(df_model, cfg.output_dir)

    # =====================================================
    # MODEL 2: Base Model (Multiple Coding)
    # =====================================================
    print("\n[STEP] Running base model (multiple coding) ...")
    base_features = get_base_features(df_model)
    base_features = report_dropped_constant_columns(df_model, base_features, "Base Model")
    print(f"[INFO] Number of base features: {len(base_features)}")
    vif_base = calculate_vif(df_model, base_features)
    vif_base.to_csv(
        cfg.output_dir / "vif_base_model.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    base_model, _ = run_ols(df_model, base_features)
    save_model_summary(base_model, cfg.output_dir / "ols_base_model_summary.txt")
    save_coefficients(base_model, cfg.output_dir / "ols_base_model_coefficients.csv")

    create_coefficient_plot(
        coef_path=cfg.output_dir / "ols_base_model_coefficients.csv",
        output_path=cfg.output_dir / "plots" / "coefplot_base_model.png",
        title="Koeffizientenplot – Basismodell (Mehrfachkodierung)",
        exclude_vars=["const", "media_type_other"],
        top_n=20,
    )

    # =====================================================
    # MODEL 3: Main Model (Primary Content)
    # =====================================================
    print("\n[STEP] Running main model (primary content) ...")
    primary_features = get_primary_base_features(df_model)
    primary_features = report_dropped_constant_columns(df_model, primary_features, "Primary Model")

    vif_primary = calculate_vif(df_model, primary_features)
    vif_primary.to_csv(
        cfg.output_dir / "vif_primary_model.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    primary_model, _ = run_ols(df_model, primary_features)
    save_model_summary(primary_model, cfg.output_dir / "ols_primary_model_summary.txt")
    save_coefficients(primary_model, cfg.output_dir / "ols_primary_model_coefficients.csv")

    create_coefficient_plot(
        coef_path=cfg.output_dir / "ols_primary_model_coefficients.csv",
        output_path=cfg.output_dir / "plots" / "coefplot_primary_model.png",
        title="Koeffizientenplot – Hauptmodell (Primary Content)",
        exclude_vars=["const", "media_type_other"],
        top_n=25,
    )

    export_primary_content_summary(
    model=primary_model,
    output_path=cfg.output_dir / "primary_content_effects_overall.csv"
    )
        # =====================================================
    # MODEL 3B: Primary Interaction Model
    # =====================================================
    print("\n[STEP] Running primary interaction model ...")
    primary_interaction_features = get_primary_interaction_features(df_model)
    primary_interaction_features = report_dropped_constant_columns(
        df_model,
        primary_interaction_features,
        "Primary Interaction Model"
    )

    vif_primary_interaction = calculate_vif(df_model, primary_interaction_features)
    vif_primary_interaction.to_csv(
        cfg.output_dir / "vif_primary_interaction_model.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    primary_interaction_model, _ = run_ols(df_model, primary_interaction_features)
    save_model_summary(
        primary_interaction_model,
        cfg.output_dir / "ols_primary_interaction_model_summary.txt",
    )
    save_coefficients(
        primary_interaction_model,
        cfg.output_dir / "ols_primary_interaction_model_coefficients.csv",
    )

    create_coefficient_plot(
        coef_path=cfg.output_dir / "ols_primary_interaction_model_coefficients.csv",
        output_path=cfg.output_dir / "plots" / "coefplot_primary_interaction_model.png",
        title="Koeffizientenplot – Primary Interaction Model",
        exclude_vars=["const", "media_type_other"],
        top_n=30,
    )


        # =====================================================
    # MODEL 3C: Fashion-only Primary Interaction Model
    # =====================================================
    print("\n[STEP] Running fashion-only primary interaction model ...")
    primary_interaction_features_fashion = get_primary_interaction_features(df_fashion)
    primary_interaction_features_fashion = report_dropped_constant_columns(
        df_fashion,
        primary_interaction_features_fashion,
        "Primary Interaction Model Fashion Only"
    )

    vif_primary_interaction_fashion = calculate_vif(df_fashion, primary_interaction_features_fashion)
    vif_primary_interaction_fashion.to_csv(
        cfg.output_dir / "vif_primary_interaction_model_fashion_only.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    primary_interaction_model_fashion, _ = run_ols(df_fashion, primary_interaction_features_fashion)
    save_model_summary(
        primary_interaction_model_fashion,
        cfg.output_dir / "ols_primary_interaction_model_fashion_only_summary.txt",
    )
    save_coefficients(
        primary_interaction_model_fashion,
        cfg.output_dir / "ols_primary_interaction_model_fashion_only_coefficients.csv",
    )

    create_coefficient_plot(
        coef_path=cfg.output_dir / "ols_primary_interaction_model_fashion_only_coefficients.csv",
        output_path=cfg.output_dir / "plots" / "coefplot_primary_interaction_model_fashion_only.png",
        title="Koeffizientenplot – Primary Interaction Model (Fashion Only)",
        exclude_vars=["const", "media_type_other"],
        top_n=30,
    )
    # =====================================================
    # MODEL 4: Contribution Model
    # =====================================================
    print("\n[STEP] Running contribution model ...")
    contribution_features = get_contribution_features(df_model)
    contribution_features = report_dropped_constant_columns(df_model, contribution_features, "Contribution Model")

    vif_contribution = calculate_vif(df_model, contribution_features)
    vif_contribution.to_csv(
        cfg.output_dir / "vif_contribution_model.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    contribution_model, _ = run_ols(df_model, contribution_features)
    save_model_summary(
        contribution_model,
        cfg.output_dir / "ols_contribution_model_summary.txt",
    )
    save_coefficients(
        contribution_model,
        cfg.output_dir / "ols_contribution_model_coefficients.csv",
    )

    create_coefficient_plot(
        coef_path=cfg.output_dir / "ols_contribution_model_coefficients.csv",
        output_path=cfg.output_dir / "plots" / "coefplot_contribution_model.png",
        title="Koeffizientenplot – Contribution Model",
        exclude_vars=["const", "media_type_other"],
        top_n=30,
    )

    # =====================================================
    # Fashion-only Contribution Model
    # =====================================================
    print("\n[STEP] Running fashion-only contribution model ...")
    contribution_features_fashion = get_contribution_features(df_fashion)
    contribution_features_fashion = report_dropped_constant_columns(
        df_fashion,
        contribution_features_fashion,
        "Contribution Model Fashion Only"
    )
    vif_contribution_fashion = calculate_vif(df_fashion, contribution_features_fashion)
    vif_contribution_fashion.to_csv(
        cfg.output_dir / "vif_contribution_model_fashion_only.csv",
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )

    contribution_model_fashion, _ = run_ols(df_fashion, contribution_features_fashion)
    save_model_summary(
        contribution_model_fashion,
        cfg.output_dir / "ols_contribution_model_fashion_only_summary.txt",
    )
    save_coefficients(
        contribution_model_fashion,
        cfg.output_dir / "ols_contribution_model_fashion_only_coefficients.csv",
    )

    create_coefficient_plot(
        coef_path=cfg.output_dir / "ols_contribution_model_fashion_only_coefficients.csv",
        output_path=cfg.output_dir / "plots" / "coefplot_contribution_model_fashion_only.png",
        title="Koeffizientenplot – Contribution Model (Fashion Only)",
        exclude_vars=["const", "media_type_other"],
        top_n=30,
    )

    # =====================================================
    # Marginal Effects for key primary variables
    # =====================================================
    print("\n[STEP] Creating marginal effects plots ...")

    marginal_specs = [
        ("primary_product_promo", "Segmentspezifischer Effekt von Product Promotion"),
        ("primary_lifestyle_experience", "Segmentspezifischer Effekt von Lifestyle & Experience"),
        ("primary_brand_identity_heritage", "Segmentspezifischer Effekt von Brand Identity & Heritage"),
        ("primary_exclusivity_scarcity", "Segmentspezifischer Effekt von Exclusivity & Scarcity"),
        ("primary_event_runway", "Segmentspezifischer Effekt von Event & Runway"),
        ("primary_collaboration", "Segmentspezifischer Effekt von Collaboration"),
    ]

    for pvar, title in marginal_specs:
        if pvar in primary_interaction_model_fashion.params.index:
            out = create_primary_segment_marginal_plot(
                model=primary_interaction_model_fashion,
                primary_var=pvar,
                output_path=cfg.output_dir / "plots" / f"marginal_{pvar}_by_segment_fashion_only.png",
                title=title,
            )
            out.to_csv(
                cfg.output_dir / f"marginal_{pvar}_by_segment_fashion_only.csv",
                index=False,
                sep=";",
                encoding="utf-8-sig",
            )
    combine_marginal_effect_exports(
        output_dir=cfg.output_dir,
        marginal_specs=marginal_specs,
        suffix="_fashion_only"
    )        

    # =====================================================
    # Segment-specific models
    # =====================================================
    print("\n[STEP] Running segment-specific models ...")
    run_segment_models(df_model, cfg.output_dir)

    print("\n[DONE] Modeling completed successfully.")
    print(f"[OUTPUT] Files saved in: {cfg.output_dir.resolve()}")



# =========================================================
# 12) ENTRY POINT
# =========================================================

if __name__ == "__main__":
    cfg = ModelConfig(
        input_csv=Path(r"C:\Users\paolo\Project_MA\ig-graph\prepared\prepared_master_dataset_final.csv"),
        output_dir=Path(r"C:\Users\paolo\Project_MA\ig-graph\modeling_output"),
        csv_sep=";",
        csv_encoding="utf-8-sig",
        epsilon=1e-6,
    )

    run_modeling(cfg)