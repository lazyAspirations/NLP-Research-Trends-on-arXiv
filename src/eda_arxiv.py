"""Exploratory analysis for the arXiv cs.CL project.

The module provides:
* SQLite loading and SQL queries (papers per year/month, associated categories,
  term counts per year);
* pandas term-count functions used by the figures and the dashboard;
* era comparisons and category-role summaries.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

from utils import as_list

DEFAULT_TERMS = [
    "transformer",
    "BERT",
    "large language model",
    "Arabic",
    "French",
    "medical",
]

# The two terms below are regularly used in the plural in abstracts.  Matching
# only the singular would under-count them by a large factor.
TERM_PATTERNS = {
    "transformer": r"\btransformers?\b",
    "BERT": r"\bBERT\b",
    "large language model": r"\blarge language models?\b",
    "Arabic": r"\bArabic\b",
    "French": r"\bFrench\b",
    "medical": r"\bmedical\b",
}
_TERM_PATTERNS_LOWER = {term.lower(): pattern for term, pattern in TERM_PATTERNS.items()}


def term_pattern(term: str) -> str:
    """Return the regular expression used for a term (case-insensitive)."""
    key = term.strip()
    return _TERM_PATTERNS_LOWER.get(key.lower(), r"\b" + re.escape(key) + r"\b")


def text_blob(df: pd.DataFrame) -> pd.Series:
    """Title + abstract, used for term matching."""
    return (df["title"].fillna("") + " " + df["abstract"].fillna("")).astype(str)


def filter_by_category(df: pd.DataFrame, category: str | None) -> pd.DataFrame:
    """Keep papers whose primary or cross-listed categories contain ``category``."""
    if not category or category == "ALL":
        return df.copy()
    target = category.strip()
    primary = df["primary_category"].astype(str).str.strip().eq(target)
    cross = df["cross_categories"].apply(lambda value: target in as_list(value))
    return df[primary | cross].copy()


def build_sqlite_db(df_clean: pd.DataFrame, db_path: Path) -> Path:
    """Load the clean table and the category/term long tables into SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        papers_sql = df_clean[
            [
                "base_id",
                "version_num",
                "title",
                "abstract",
                "year",
                "year_month",
                "primary_category",
                "cross_categories_joined",
                "num_authors",
            ]
        ].copy()
        papers_sql.to_sql("papers", conn, if_exists="replace", index=False)

        category_rows: list[dict] = []
        for record in df_clean.to_dict(orient="records"):
            base_id = record.get("base_id", "")
            year = record.get("year")
            primary = str(record.get("primary_category") or "").strip()
            if primary:
                category_rows.append(
                    {"base_id": base_id, "year": year, "category": primary, "role": "primary"}
                )
            for category in as_list(record.get("cross_categories")):
                category_rows.append(
                    {"base_id": base_id, "year": year, "category": category, "role": "cross_listed"}
                )

        pd.DataFrame(category_rows).to_sql("paper_categories", conn, if_exists="replace", index=False)

        # One row per (paper, default term) match.  The term matching itself is
        # done in pandas because SQLite has no regex word-boundary operator;
        # the SQL query below then aggregates the table, as required by the book.
        text = text_blob(df_clean)
        term_rows: list[dict] = []
        for term in DEFAULT_TERMS:
            matched = text.str.contains(term_pattern(term), regex=True, flags=re.IGNORECASE)
            for base_id, year in zip(df_clean.loc[matched, "base_id"], df_clean.loc[matched, "year"]):
                term_rows.append({"base_id": base_id, "year": int(year), "term": term})

        pd.DataFrame(term_rows, columns=["base_id", "year", "term"]).to_sql(
            "paper_terms", conn, if_exists="replace", index=False
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def run_sql_queries(db_path: Path) -> dict[str, pd.DataFrame]:
    """Run the SQL queries used in the analysis and dashboard."""
    conn = sqlite3.connect(db_path)
    try:
        papers_per_year = pd.read_sql_query(
            """
            SELECT year,
                   COUNT(*) AS paper_count,
                   ROUND(AVG(num_authors), 2) AS avg_authors,
                   MIN(num_authors) AS min_authors,
                   MAX(num_authors) AS max_authors
            FROM papers
            WHERE year IS NOT NULL
            GROUP BY year
            ORDER BY year
            """,
            conn,
        )

        papers_per_month = pd.read_sql_query(
            """
            SELECT year_month,
                   COUNT(*) AS paper_count,
                   ROUND(AVG(num_authors), 2) AS avg_authors
            FROM papers
            WHERE year_month IS NOT NULL
            GROUP BY year_month
            ORDER BY year_month
            """,
            conn,
        )

        associated_categories = pd.read_sql_query(
            """
            SELECT pc.category,
                   pc.role,
                   COUNT(*) AS occurrences,
                   COUNT(DISTINCT pc.base_id) AS distinct_papers
            FROM paper_categories pc
            JOIN (
                SELECT DISTINCT base_id
                FROM paper_categories
                WHERE category = 'cs.CL'
            ) cl
              ON pc.base_id = cl.base_id
            WHERE pc.category != 'cs.CL'
            GROUP BY pc.category, pc.role
            ORDER BY occurrences DESC
            LIMIT 25
            """,
            conn,
        )

        term_counts_per_year = pd.read_sql_query(
            """
            SELECT t.year,
                   t.term,
                   COUNT(*) AS paper_count,
                   p.total_papers,
                   ROUND(100.0 * COUNT(*) / p.total_papers, 2) AS share_pct
            FROM paper_terms t
            JOIN (
                SELECT year, COUNT(*) AS total_papers
                FROM papers
                GROUP BY year
            ) p
              ON t.year = p.year
            GROUP BY t.year, t.term
            ORDER BY t.term, t.year
            """,
            conn,
        )

        primary_category_counts = pd.read_sql_query(
            """
            SELECT primary_category,
                   COUNT(*) AS paper_count
            FROM papers
            GROUP BY primary_category
            ORDER BY paper_count DESC
            LIMIT 20
            """,
            conn,
        )
    finally:
        conn.close()

    return {
        "papers_per_year": papers_per_year,
        "papers_per_month": papers_per_month,
        "associated_categories": associated_categories,
        "term_counts_per_year": term_counts_per_year,
        "primary_category_counts": primary_category_counts,
    }


def compute_yearly_term_trends(
    df_clean: pd.DataFrame,
    terms: list[str] | None = None,
    associated_category: str | None = None,
) -> pd.DataFrame:
    """Compute yearly paper counts and shares for one or more terms."""
    terms = terms or DEFAULT_TERMS
    df = df_clean[df_clean["year"].notna()].copy()
    df["year"] = df["year"].astype(int)

    if associated_category and associated_category != "ALL":
        df = filter_by_category(df, associated_category)

    if df.empty:
        return pd.DataFrame(columns=["year", "term", "paper_count", "total_papers", "share_pct"])

    text = text_blob(df)
    totals_by_year = df.groupby("year").size().rename("total_papers")
    records: list[dict] = []

    for term in terms:
        clean_term = term.strip()
        if not clean_term:
            continue
        matched = text.str.contains(term_pattern(clean_term), regex=True, flags=re.IGNORECASE)
        counts_by_year = matched.groupby(df["year"]).sum().astype(int)
        for year, total in totals_by_year.items():
            count = int(counts_by_year.get(year, 0))
            share_pct = (count / total * 100.0) if total else 0.0
            records.append(
                {
                    "year": int(year),
                    "term": clean_term,
                    "paper_count": count,
                    "total_papers": int(total),
                    "share_pct": round(share_pct, 2),
                }
            )

    return pd.DataFrame(records).sort_values(["term", "year"]).reset_index(drop=True)


def compare_eras(df_clean: pd.DataFrame, terms: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Compare the pre-LLM (2019-2022) and LLM (2023-2025) eras."""
    terms = terms or DEFAULT_TERMS
    df = df_clean[df_clean["year"].notna()].copy()
    df["year"] = df["year"].astype(int)
    df["era"] = df["year"].apply(
        lambda year: "2019–2022 (Pre-LLM Surge)" if int(year) <= 2022 else "2023–2025 (LLM Expansion)"
    )

    era_overview = (
        df.groupby("era", as_index=False)
        .agg(
            total_papers=("base_id", "count"),
            avg_annual_papers=("year", lambda series: round(len(series) / series.nunique(), 1)),
            mean_authors=("num_authors", lambda series: round(series.mean(), 2)),
            median_authors=("num_authors", lambda series: round(series.median(), 1)),
        )
    )

    text = text_blob(df)
    era_totals = df.groupby("era").size()
    term_rows: list[dict] = []
    for term in terms:
        matched = text.str.contains(term_pattern(term), regex=True, flags=re.IGNORECASE)
        for era, total in era_totals.items():
            count = int(matched[df["era"] == era].sum())
            term_rows.append(
                {
                    "era": era,
                    "term": term,
                    "paper_count": count,
                    "share_pct": round((count / total * 100.0) if total else 0.0, 2),
                }
            )

    return {
        "era_overview": era_overview,
        "era_terms": pd.DataFrame(term_rows),
    }


def monthly_stats(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Monthly paper count and author statistics."""
    return (
        df_clean.groupby("year_month", as_index=False)
        .agg(
            paper_count=("base_id", "count"),
            mean_authors=("num_authors", "mean"),
            median_authors=("num_authors", "median"),
        )
        .sort_values("year_month")
    )


def summarize_category_roles(
    associated_categories: pd.DataFrame,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    """Pivot the associated-category query into primary / cross-listed columns."""
    pivot = associated_categories.pivot_table(
        index="category",
        columns="role",
        values="occurrences",
        aggfunc="sum",
        fill_value=0,
    )
    if "primary" not in pivot.columns:
        pivot["primary"] = 0
    if "cross_listed" not in pivot.columns:
        pivot["cross_listed"] = 0

    pivot["total"] = pivot["primary"] + pivot["cross_listed"]
    pivot["cross_listed_pct"] = (
        (pivot["cross_listed"] / pivot["total"].replace(0, pd.NA)) * 100
    ).fillna(0).round(1)
    pivot = pivot.reset_index()

    if categories:
        pivot = pivot[pivot["category"].isin(categories)]

    return pivot.sort_values("total", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    df_clean = pd.read_parquet(data_dir / "arxiv_cs_cl_clean.parquet")

    db_path = build_sqlite_db(df_clean, data_dir / "arxiv_cs_cl.sqlite")
    results = run_sql_queries(db_path)
    for name, table in results.items():
        output = data_dir / f"{name}.csv"
        table.to_csv(output, index=False)
        print(f"Saved {output} ({len(table):,} rows)")
