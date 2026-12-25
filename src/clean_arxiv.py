"""Cleaning and quality audit for the arXiv cs.CL extraction.

The module turns the XML records collected by ``extract_arxiv.py`` into one
clean table: one row per paper (latest version), with parsed dates, author
counts, primary and cross-listed categories, and a documented cleaning log.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from extract_arxiv import parse_entries
from utils import as_list


def strip_version(arxiv_id: str) -> str:
    """Example: http://arxiv.org/abs/2401.02981v2 -> http://arxiv.org/abs/2401.02981."""
    return re.sub(r"v\d+$", "", str(arxiv_id).strip())


def extract_version_num(arxiv_id: str) -> int:
    match = re.search(r"v(\d+)$", str(arxiv_id).strip())
    return int(match.group(1)) if match else 1


def canonical_author_key(name: str) -> str:
    """Normalize case, accents, and punctuation to detect author spelling variants."""
    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[^a-z\s]", " ", ascii_name.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def load_all_raw_entries(raw_dir: Path, pattern: str = "cs.CL_*.xml") -> pd.DataFrame:
    """Parse every raw XML page and keep the source file name for provenance."""
    rows: list[dict] = []
    for xml_path in sorted(raw_dir.glob(pattern)):
        parsed = parse_entries(xml_path.read_text(encoding="utf-8"))
        for record in parsed:
            record["source_file"] = xml_path.name
        rows.extend(parsed)
    return pd.DataFrame(rows)


def _author_variant_map(df: pd.DataFrame) -> dict[str, set[str]]:
    variant_map: dict[str, set[str]] = {}
    for author_list in df["authors"]:
        for name in as_list(author_list):
            key = canonical_author_key(name)
            if key:
                variant_map.setdefault(key, set()).add(name)
    return variant_map


def audit_clean_df(df: pd.DataFrame) -> dict:
    """Compute quality and structure metrics on a cleaned DataFrame."""
    norm_title = (
        df["title"]
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9\s]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    all_author_names = [
        name
        for author_list in df["authors"]
        for name in as_list(author_list)
    ]
    variant_map = _author_variant_map(df)

    return {
        "final_clean_rows": int(len(df)),
        "unique_base_ids": int(df["base_id"].nunique()),
        "papers_with_version_gt_1": int((df["version_num"] > 1).sum()),
        "max_version_num": int(df["version_num"].max()) if len(df) else 0,
        "primary_cs_cl_papers": int((df["primary_category"] == "cs.CL").sum()),
        "cross_listed_into_cs_cl": int((df["primary_category"] != "cs.CL").sum()),
        "papers_with_cross_categories": int((df["num_cross_categories"] > 0).sum()),
        "duplicate_normalized_titles": int(norm_title.duplicated().sum()),
        "total_author_mentions": int(len(all_author_names)),
        "unique_author_strings": int(len(set(all_author_names))),
        "author_spelling_variant_groups": int(sum(1 for v in variant_map.values() if len(v) > 1)),
        "mean_authors": round(float(df["num_authors"].mean()), 2) if len(df) else 0.0,
        "median_authors": float(df["num_authors"].median()) if len(df) else 0.0,
        "max_authors": int(df["num_authors"].max()) if len(df) else 0,
    }


def get_author_variant_examples(df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Show author names that collapse to the same canonical key."""
    variant_map = _author_variant_map(df)

    rows = [
        {"canonical_key": key, "variant_count": len(variants), "variants": " | ".join(sorted(variants))}
        for key, variants in variant_map.items()
        if len(variants) > 1
    ]
    if not rows:
        return pd.DataFrame(columns=["canonical_key", "variant_count", "variants"])
    return (
        pd.DataFrame(rows)
        .sort_values(["variant_count", "canonical_key"], ascending=[False, True])
        .head(limit)
        .reset_index(drop=True)
    )


def get_duplicate_title_examples(df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Show papers whose normalized titles are duplicated."""
    norm_title = (
        df["title"]
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9\s]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    mask = norm_title.duplicated(keep=False)
    if not mask.any():
        return pd.DataFrame(columns=["base_id", "year", "primary_category", "title"])
    return (
        df.loc[mask, ["base_id", "year", "primary_category", "title"]]
        .assign(_normalized_title=norm_title[mask])
        .sort_values(["_normalized_title", "year"])
        .drop(columns=["_normalized_title"])
        .head(limit)
        .reset_index(drop=True)
    )


def clean_arxiv_df(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run the documented cleaning pipeline and return the clean table + log."""
    if df_raw.empty:
        raise ValueError("df_raw is empty; cannot run the cleaning pipeline without raw records.")

    log: dict[str, int | float] = {"initial_rows": int(len(df_raw))}
    df = df_raw.copy()

    # 1. Normalize base ID and version number.
    df["base_id"] = df["id"].astype(str).apply(strip_version)
    df["version_num"] = df["id"].astype(str).apply(extract_version_num)

    # 2. Clean text fields and check missing/empty values.
    df["title"] = df["title"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["abstract"] = df["abstract"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["primary_category"] = df["primary_category"].astype(str).str.strip()

    log["empty_base_id"] = int((df["base_id"] == "").sum())
    log["empty_title"] = int((df["title"] == "").sum())
    log["empty_abstract"] = int((df["abstract"] == "").sum())
    log["empty_primary_category"] = int((df["primary_category"] == "").sum())

    df = df[(df["base_id"] != "") & (df["title"] != "") & (df["abstract"] != "")].copy()
    log["rows_after_missing_drop"] = int(len(df))

    # 3. Parse UTC timestamps cleanly (no Period timezone warning).
    df["published_dt"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df["updated_dt"] = pd.to_datetime(df["updated"], utc=True, errors="coerce")
    log["invalid_published_dates"] = int(df["published_dt"].isna().sum())
    df = df[df["published_dt"].notna()].copy()

    # 4. Deduplicate by base_id, keeping the highest version / latest update.
    df = df.sort_values(["base_id", "version_num", "updated_dt", "published_dt"])
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["base_id"], keep="last").copy()
    log["duplicate_versions_removed"] = int(before_dedup - len(df))

    # 5. Derived date, author and category helper columns.
    df["year"] = df["published_dt"].dt.year.astype(int)
    df["year_month"] = df["published_dt"].dt.tz_convert(None).dt.strftime("%Y-%m")
    df["num_authors"] = df["authors"].apply(lambda value: len(as_list(value)))
    df["authors_joined"] = df["authors"].apply(lambda value: " | ".join(as_list(value)))
    df["cross_categories"] = df["cross_categories"].apply(as_list)
    df["all_categories"] = df["all_categories"].apply(as_list)
    df["num_cross_categories"] = df["cross_categories"].apply(len)
    df["has_cross_categories"] = df["num_cross_categories"] > 0
    df["primary_is_cs_cl"] = df["primary_category"].eq("cs.CL")
    df["cross_categories_joined"] = df["cross_categories"].apply(lambda values: ", ".join(values))

    df = df.sort_values(["published_dt", "base_id"]).reset_index(drop=True)
    log.update(audit_clean_df(df))
    return df, log


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "raw"
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading raw XML pages from {raw_dir} ...")
    df_raw = load_all_raw_entries(raw_dir)
    print(f"Raw records: {len(df_raw):,}")

    df_clean, cleaning_log = clean_arxiv_df(df_raw)
    print(f"Clean records: {len(df_clean):,}")

    df_clean.to_parquet(data_dir / "arxiv_cs_cl_clean.parquet", index=False)
    df_clean.to_csv(data_dir / "arxiv_cs_cl_clean.csv", index=False)
    pd.DataFrame([cleaning_log]).to_csv(data_dir / "cleaning_log.csv", index=False)

    print(f"Saved parquet, CSV and cleaning_log.csv in {data_dir}")
