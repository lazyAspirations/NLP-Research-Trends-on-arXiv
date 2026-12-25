"""Interactive Streamlit dashboard for the arXiv cs.CL project.

Run from the repository root:

    streamlit run dashboard/app.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from eda_arxiv import (  # noqa: E402
    compute_yearly_term_trends,
    filter_by_category,
    monthly_stats,
    term_pattern,
    text_blob,
)

st.set_page_config(
    page_title="arXiv cs.CL Explorer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    path = ROOT / "data" / "arxiv_cs_cl_clean.parquet"
    if not path.exists():
        st.error(
            "The clean data file was not found. Run notebooks 01 and 02 first, "
            "or place `arxiv_cs_cl_clean.parquet` in the `data/` folder."
        )
        st.stop()
    frame = pd.read_parquet(path)
    frame["year"] = frame["year"].astype(int)
    return frame


@st.cache_data(show_spinner=False)
def category_options(df: pd.DataFrame) -> list[str]:
    cross = (
        df["cross_categories_joined"]
        .fillna("")
        .str.split(",")
        .explode()
        .str.strip()
    )
    counts = cross[cross.ne("")].value_counts()
    top = [category for category in counts.head(20).index if category != "cs.CL"]
    return ["ALL"] + top


def shares_chart(trend: pd.DataFrame, term: str, category: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(trend["year"], trend["share_pct"], marker="o", linewidth=2.4, color="#2b5c8f")
    ax.fill_between(trend["year"], trend["share_pct"], color="#2b5c8f", alpha=0.12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of papers (%)")
    ax.set_title(f"Yearly share of “{term}” — category filter: {category}")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig


def volume_chart(yearly: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    bars = ax.bar(yearly["year"].astype(str), yearly["paper_count"], color="#1b7837", alpha=0.88)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of papers")
    ax.set_title("Papers per year in the filtered corpus")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    fig.tight_layout()
    return fig


def monthly_chart(monthly: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.plot(monthly["year_month"], monthly["paper_count"], color="#6a3d9a", linewidth=1.8)
    ax.fill_between(range(len(monthly)), monthly["paper_count"], color="#6a3d9a", alpha=0.12)
    tick_idx = list(range(0, len(monthly), 6))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([monthly.loc[i, "year_month"] for i in tick_idx], rotation=35, ha="right")
    ax.set_xlabel("Month")
    ax.set_ylabel("Papers")
    ax.set_title("Monthly volume in the filtered corpus")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def categories_chart(df: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    cross = df["cross_categories_joined"].fillna("").str.split(",").explode().str.strip()
    counts = cross[cross.ne("")].value_counts().head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.barh(counts.index, counts.values, color="#4575b4")
    ax.set_xlabel("Number of papers")
    ax.set_ylabel("Associated category")
    ax.set_title(f"Top {top_n} associated categories in the filtered corpus")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


df = load_data()
category_list = category_options(df)

st.sidebar.title("Filters")
st.sidebar.caption("The dashboard reads the cleaned parquet table; every filter is applied immediately.")

term = st.sidebar.text_input(
    "Term",
    value="large language model",
    help="Case-insensitive whole-word search in titles and abstracts. "
    "The default terms also include their plural form.",
)
category = st.sidebar.selectbox("Associated category", category_list, index=0)
year_min, year_max = int(df["year"].min()), int(df["year"].max())
year_range = st.sidebar.slider("Year range", year_min, year_max, (year_min, year_max))

st.sidebar.divider()
st.sidebar.markdown(
    """
    **Data**  
    arXiv API, category `cs.CL`, 2019–2025.  
    Metadata licence: CC0.  
    One row per paper (latest version).
    """
)
st.sidebar.markdown("**Project**  \nGroup 10 — DEAV 2026–2027")

st.title("📚 arXiv cs.CL Explorer")
st.caption(
    "NLP research trends on arXiv: paper volume, authorship, term shares and associated categories. "
    "Use the sidebar to enter a term and filter by an associated category."
)

filtered = filter_by_category(df, category)
filtered = filtered[filtered["year"].between(year_range[0], year_range[1])].copy()

if filtered.empty:
    st.warning("No papers match the current filters. Widen the year range or choose another category.")
    st.stop()

trend = compute_yearly_term_trends(filtered, terms=[term]) if term.strip() else pd.DataFrame()
matching_papers = 0
if not trend.empty:
    matching_papers = int(trend["paper_count"].sum())

latest_year = int(trend["year"].max()) if not trend.empty else year_range[1]
latest_share = float(trend.loc[trend["year"] == latest_year, "share_pct"].iloc[0]) if not trend.empty else 0.0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Papers in corpus", f"{len(filtered):,}")
col2.metric("Matching papers", f"{matching_papers:,}")
col3.metric(f"Share in {latest_year}", f"{latest_share:.1f}%")
col4.metric("Mean authors", f"{filtered['num_authors'].mean():.2f}")

tab_term, tab_overview, tab_categories, tab_papers, tab_about = st.tabs(
    ["Term over time", "Field overview", "Associated categories", "Matching papers", "About"]
)

with tab_term:
    st.subheader(f"Yearly share of “{term}”")
    if trend.empty:
        st.info("Enter a term to compute its yearly share.")
    else:
        fig = shares_chart(trend, term, category)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.dataframe(
            trend.rename(
                columns={
                    "year": "Year",
                    "term": "Term",
                    "paper_count": "Matching papers",
                    "total_papers": "Total papers",
                    "share_pct": "Share (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download this table as CSV",
            data=trend.to_csv(index=False).encode("utf-8"),
            file_name=f"term_{term.replace(' ', '_')}_{category}.csv",
            mime="text/csv",
        )
        st.caption(
            "Share = matching papers ÷ all papers in the filtered corpus for that year. "
            "A paper is counted once per term even if the term appears several times."
        )

with tab_overview:
    st.subheader("Annual and monthly volume")
    yearly = filtered.groupby("year", as_index=False).agg(
        paper_count=("base_id", "count"),
        mean_authors=("num_authors", "mean"),
    )
    left, right = st.columns(2)
    with left:
        fig = volume_chart(yearly)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        fig = monthly_chart(monthly_stats(filtered))
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.subheader("Authorship")
    author_table = filtered.groupby("year", as_index=False).agg(
        papers=("base_id", "count"),
        mean_authors=("num_authors", "mean"),
        median_authors=("num_authors", "median"),
        max_authors=("num_authors", "max"),
    )
    st.dataframe(author_table.round(2), use_container_width=True, hide_index=True)

with tab_categories:
    st.subheader("Categories most often associated with cs.CL")
    fig = categories_chart(filtered)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Counts use the cross-listed categories of the papers in the filtered corpus. "
        "A paper can appear in several categories."
    )

with tab_papers:
    st.subheader("Matching papers")
    if not term.strip():
        st.info("Enter a term to list matching papers.")
    else:
        pattern = term_pattern(term)
        mask = text_blob(filtered).str.contains(pattern, regex=True, flags=re.IGNORECASE)
        matches = filtered.loc[mask, ["base_id", "year", "title", "primary_category", "num_authors"]].copy()
        matches["link"] = matches["base_id"].str.replace("http://", "https://", regex=False)
        matches = matches.sort_values(["year", "title"], ascending=[False, True])
        st.write(f"{len(matches):,} matching paper(s). Showing the 200 most recent.")
        st.dataframe(
            matches.head(200).rename(
                columns={
                    "base_id": "arXiv ID",
                    "year": "Year",
                    "title": "Title",
                    "primary_category": "Primary category",
                    "num_authors": "Authors",
                    "link": "Link",
                }
            ),
            use_container_width=True,
            hide_index=True,
            column_config={"Link": st.column_config.LinkColumn("Link")},
        )
        st.download_button(
            "Download all matching papers as CSV",
            data=matches.to_csv(index=False).encode("utf-8"),
            file_name=f"papers_{term.replace(' ', '_')}.csv",
            mime="text/csv",
        )

with tab_about:
    st.subheader("About this dashboard")
    st.markdown(
        """
        **Source.** arXiv API (`http://export.arxiv.org/api/query`), category `cs.CL`,
        monthly date windows from January 2019 to December 2025.

        **Licence.** arXiv metadata are released under CC0. The raw XML pages are
        kept in `raw/` (188 MB) and are not uploaded; `src/extract_arxiv.py`
        downloads them again.

        **Cleaning.** One row per paper (latest version), parsed dates, author
        lists, primary and cross-listed categories. See notebook 02 for the
        cleaning log.

        **Term matching.** Case-insensitive whole-word search in title + abstract.
        The default terms `transformer` and `large language model` also match
        their plural forms; this is stated in the methodology.

        **Limits.** The analysis uses metadata, not full text. arXiv categories
        are author-declared. Author names are not disambiguated; only the number
        of authors per paper is analysed. The corpus covers cs.CL and papers
        cross-listed into cs.CL, so it is not the whole of NLP research.
        """
    )

st.divider()
st.caption(
    "Group 10 — Ould Mahmoudi Haroun (coordinator), Karassane Sidahmed, Aissat Moncef. "
    "Module: Data Extraction, Analysis and Visualisation, 2026–2027."
)
