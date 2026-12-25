"""Final figures for the arXiv cs.CL project.

Each function writes one PNG at 200 dpi and returns its path.  The design
choices are documented in notebook 04 and in the slides.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_yearly_volume_and_authors(papers_per_year: pd.DataFrame, out_path: Path) -> Path:
    """Two aligned panels: annual volume (bars) and mean authors (line).

    A dual-axis chart was avoided because the two scales are unrelated and the
    value labels overlapped; two panels are easier to read and compare.
    """
    df = papers_per_year.sort_values("year")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    years = df["year"].astype(str)
    bars = ax1.bar(years, df["paper_count"], color="#2b5c8f", alpha=0.88, zorder=2)
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of papers")
    ax1.set_title("Annual volume")
    ax1.set_ylim(0, df["paper_count"].max() * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    for bar in bars:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            height + df["paper_count"].max() * 0.02,
            f"{int(height):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1f3f63",
        )

    ax2.plot(years, df["avg_authors"], color="#d95f02", marker="o", linewidth=2.4, zorder=2)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Mean authors per paper")
    ax2.set_title("Authorship")
    ax2.set_ylim(max(0, df["avg_authors"].min() - 0.5), df["avg_authors"].max() + 0.6)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    for x_value, y_value in zip(years, df["avg_authors"]):
        ax2.annotate(
            f"{y_value:.2f}",
            xy=(x_value, y_value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#b34700",
            fontweight="bold",
        )

    fig.suptitle("arXiv cs.CL: annual paper volume and mean authors per paper (2019–2025)", fontsize=13)
    fig.tight_layout()
    return _save(fig, out_path)


def plot_monthly_volume(monthly_stats: pd.DataFrame, out_path: Path) -> Path:
    df = monthly_stats.sort_values("year_month").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(df["year_month"], df["paper_count"], color="#1b7837", linewidth=1.8)
    ax.fill_between(range(len(df)), df["paper_count"], color="#1b7837", alpha=0.15)

    tick_idx = list(range(0, len(df), 6))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([df.loc[i, "year_month"] for i in tick_idx], rotation=35, ha="right")
    ax.set_xlabel("Month (YYYY-MM)")
    ax.set_ylabel("Monthly paper count")
    ax.set_title("Monthly arXiv cs.CL paper volume (2019–2025)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_associated_categories(associated_categories: pd.DataFrame, out_path: Path, top_n: int = 12) -> Path:
    pivot = associated_categories.pivot_table(
        index="category",
        columns="role",
        values="occurrences",
        aggfunc="sum",
        fill_value=0,
    )
    pivot["total"] = pivot.sum(axis=1)
    top_df = pivot.sort_values("total", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    primary_vals = top_df["primary"] if "primary" in top_df.columns else 0
    cross_vals = top_df["cross_listed"] if "cross_listed" in top_df.columns else 0

    ax.barh(top_df.index, primary_vals, color="#4575b4", label="Primary")
    ax.barh(top_df.index, cross_vals, left=primary_vals, color="#91bfdb", label="Cross-listed")
    ax.set_xlabel("Number of paper associations")
    ax.set_ylabel("arXiv category")
    ax.set_title(f"Top {top_n} categories associated with cs.CL (2019–2025)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_term_shares(term_shares_pivot: pd.DataFrame, out_path: Path) -> Path:
    df = term_shares_pivot.sort_index()

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for column in df.columns:
        ax.plot(df.index.astype(str), df[column], marker="o", linewidth=2.0, label=column)

    ax.set_xlabel("Year")
    ax.set_ylabel("Share of annual cs.CL papers (%)")
    ax.set_title("Yearly share (%) of key NLP terms in cs.CL (2019–2025)")
    ax.legend(title="Term", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_term_heatmap(term_shares_pivot: pd.DataFrame, out_path: Path) -> Path:
    df = term_shares_pivot.sort_index().T

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    im = ax.imshow(df.values, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns.astype(str))
    ax.set_yticks(range(len(df.index)))
    ax.set_yticklabels(df.index.astype(str))
    ax.set_xlabel("Year")
    ax.set_ylabel("Term")
    ax.set_title("Heatmap of yearly term share (%) in cs.CL (2019–2025)")

    colorbar = fig.colorbar(im, ax=ax)
    colorbar.set_label("Share (%)")

    max_value = df.values.max() if df.values.size else 1.0
    for row in range(len(df.index)):
        for column in range(len(df.columns)):
            value = df.values[row, column]
            text_color = "white" if value > max_value * 0.55 else "#111111"
            ax.text(column, row, f"{value:.2f}%", ha="center", va="center", fontsize=8.5, color=text_color)

    fig.tight_layout()
    return _save(fig, out_path)


def plot_author_distribution(df_clean: pd.DataFrame, out_path: Path, year_max: int = 15) -> Path:
    """Box plot of authors per paper by year (outliers hidden for readability)."""
    years = sorted(df_clean["year"].dropna().unique())
    data = [df_clean.loc[df_clean["year"] == year, "num_authors"].dropna() for year in years]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.boxplot(data, labels=[str(int(year)) for year in years], showfliers=False, patch_artist=True)
    ax.set_xlabel("Year")
    ax.set_ylabel("Authors per paper")
    ax.set_ylim(0, year_max)
    ax.set_title("Distribution of authors per paper by year (outliers above 15 hidden)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    return _save(fig, out_path)
