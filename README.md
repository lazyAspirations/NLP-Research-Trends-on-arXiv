# Project 3 — NLP Research Trends on arXiv (cs.CL, 2019–2025)

**Group 10** — DEAV 2026–2027  
Ould Mahmoudi Haroun (coordinator) · Karassane Sidahmed · Aissat Moncef  
Master 2 Data Science & NLP · Saad Dahlab University – Blida 1

This repository contains the full pipeline for the project: extraction from the
arXiv API, quality audit and cleaning, exploratory analysis with pandas and SQL,
the final figures, an interactive Streamlit dashboard, the slide deck and the
one-page statements.

The analysis covers **87,631 papers** submitted to **cs.CL** between
**1 January 2019** and **31 December 2025**. The extraction snapshot is
**27 November 2026**. arXiv metadata are **CC0**; the raw XML pages are not
redistributed (187.86 MB, above the 50 MB upload limit).

## Headline results

| Question | Answer |
|---|---|
| Papers per year | 5,393 (2019) → 23,767 (2025), **4.4×** |
| Mean authors | 4.07 (2019) → 6.27 (2025), **+54%** |
| Papers with > 10 authors | 1.28% → **8.49%** |
| Share mentioning large language model(s) | 0.19% → **56.67%** |
| Share mentioning BERT | 9.35% → **2.34%** |
| Top associated category | **cs.AI** (32,233 links), then cs.LG (23,605) |
| Papers with a cross-listed category | **65.4%** |

The full argument, limits and next steps are in [`docs/CONCLUSIONS.md`](docs/CONCLUSIONS.md).

## Quick start

Requires **Python 3.11+** (tested with Python 3.13 on Windows).

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run the dashboard (the clean parquet must exist)
python -m streamlit run dashboard/app.py
```

The dashboard opens at <http://localhost:8501>. If `data/arxiv_cs_cl_clean.parquet`
is missing, run notebooks 01 and 02 first (see below).

To browse the notebooks:

```bash
python -m jupyter lab
```

or open the `.ipynb` files in VS Code with the Python/Jupyter extension.

## Repository layout

```text
project3_arxiv_nlp/
├── raw/                     # 214 raw XML pages (187.86 MB; not uploaded)
├── data/                    # clean table + analysis tables (large files excluded)
├── notebooks/               # 01–05, executed top-to-bottom
├── src/                     # reusable extraction, cleaning, EDA and plotting code
├── figures/                 # six final figures at 200 dpi + thumbnails
├── dashboard/               # Streamlit app + screenshots
├── slides/                  # PPTX + PDF + build script
├── docs/                    # provenance, data dictionary, conclusions, statements
├── submission/              # email draft + code zip
├── requirements.txt
└── README.md
```

## Notebooks

| Notebook | Part | What it does |
|---|---|---|
| `01_extraction.ipynb` | 1 | API query, monthly windows, raw XML, inventory with SHA-256 |
| `02_quality_cleaning.ipynb` | 2 | Quality audit, cleaning decisions, one row per paper, parquet/CSV/SQLite |
| `03_exploratory_analysis.ipynb` | 3 | Four guiding questions with pandas + SQL, key facts, analysis tables |
| `04_visualisations.ipynb` | 4 | Six final figures and the design rationale for each |
| `05_dashboard.ipynb` | 5 | ipywidgets prototype + instructions for the production Streamlit app |

All notebooks use a small bootstrap that finds the project root from any working
directory. They do **not** depend on Google Colab or Google Drive.

### Re-running the notebooks

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_extraction.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_quality_cleaning.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/03_exploratory_analysis.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/04_visualisations.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/05_dashboard.ipynb
```

Notebook 01 is **offline by default**: it parses the XML pages already in `raw/` and
skips the live API test (`RUN_LIVE_API_TEST = False`). To download the raw data
again, run:

```bash
python src/extract_arxiv.py --start-year 2019 --end-year 2025
```

This takes about **75 minutes** because the API asks for a 3.2-second pause between
requests. Existing months are skipped, so the command is safe to re-run.

A five-record live check of the same code path (used in the Part 1 demo):

```bash
python src/demo_extract.py --records 5
```

## Dashboard

The production dashboard is `dashboard/app.py` (Streamlit). It reads
`data/arxiv_cs_cl_clean.parquet` and offers:

* a **term** input (case-insensitive whole-word search in title + abstract);
* an **associated-category** filter (primary or cross-listed);
* a **year range** slider (2019–2025);
* KPI cards: corpus size, matching papers, latest share, mean authors;
* tabs for the term trend, field overview, associated categories, matching papers
  and an “About” section with source, licence, method and limits;
* **CSV export** of the trend table and of every matching paper.

A short demo route:

1. Type **RAG** → 2,083 papers; 5.39% of 2025 papers.
2. Filter **cs.IR** → 26.42% of cs.IR papers in 2025.
3. Type **Arabic** → about 1.1% overall; 0.58% of cs.LG in 2025.
4. Download the matching-papers CSV.

Screenshots are in `dashboard/screenshots/`.

## Data files

### Included (small)

| File | Purpose |
|---|---|
| `data/raw_inventory.csv` | 214 raw pages with size and SHA-256 |
| `data/cleaning_log.csv` | Quality-audit counters |
| `data/extraction_provenance.csv` | Source, period, licence, extraction method |
| `data/papers_per_year.csv`, `data/papers_per_month.csv` | Volume and author statistics |
| `data/yearly_term_counts.csv`, `data/yearly_term_shares_pct.csv` | Term tables |
| `data/term_counts_per_year.csv` | Long-term table used by SQL |
| `data/associated_categories.csv`, `data/top_category_roles.csv` | Category links |
| `data/era_overview.csv`, `data/era_term_comparison.csv` | Pre-LLM vs LLM eras |
| `data/key_facts.csv` | Headline numbers used in the slides |

### Not included (large, regenerate locally)

| File | Size | How to regenerate |
|---|---:|---|
| `raw/*.xml` | 187.86 MB | `python src/extract_arxiv.py` |
| `data/arxiv_cs_cl_clean.parquet` | 71.5 MB | Notebook 02 |
| `data/arxiv_cs_cl_clean.csv` | 142.6 MB | Notebook 02 |
| `data/arxiv_cs_cl.sqlite` | 149.6 MB | Notebook 03 (or `python src/eda_arxiv.py`) |

The full schema is in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md); the
source, timestamps, counts and checksums are in
[`docs/PROVENANCE.md`](docs/PROVENANCE.md).

**Source link:** the API is documented at
<https://info.arxiv.org/help/api/user-manual.html>; the category listing is
<https://arxiv.org/list/cs.CL/recent>. Because the query changes every day, the
reproducible "link" is the script: `src/extract_arxiv.py` builds the exact
`cat:cs.CL` query for each monthly window and stores the returned XML unchanged.

## Figures

| Figure | Message |
|---|---|
| `figures/01_papers_per_year_and_authors.png` | 4.4× volume growth and 4.07 → 6.27 mean authors, as two panels |
| `figures/02_monthly_paper_volume.png` | Monthly output, 2019–2025; peak May 2025 |
| `figures/03_top_associated_categories.png` | Primary vs cross-listed links to cs.CL |
| `figures/04_term_shares_trends.png` | LLM(s) rise, BERT decline, transformer plateau |
| `figures/05_year_term_heatmap.png` | Year × term shares as a matrix |
| `figures/06_author_distribution.png` | Distribution of authors per paper; the tail grows |

## Slides and statements

| Deliverable | File |
|---|---|
| Slides (PDF for email) | `slides/Group10_slides.pdf` |
| Slides (editable, speaker notes) | `slides/Group10_slides.pptx` |
| AI-use statement (PDF + DOCX) | `docs/Group10_AI_use_statement.pdf`, `.docx` |
| Contribution statement (PDF + DOCX) | `docs/Group10_contribution_statement.pdf`, `.docx` |
| Email draft | `submission/EMAIL_DRAFT.md` |
| Code archive | `submission/Group10_code.zip` |

The slide deck follows the brief: title, roadmap, three slides per part,
conclusions and a questions slide. Part 1 includes a live extraction demo; Part 5
includes a live dashboard demo. Speaker notes with timing and handover sentences
are embedded in the PPTX.

## Method notes

* **Plural-aware term matching.** `transformer` also matches `transformers`, and
  `large language model` also matches `large language models`. Matching only the
  singular gives 4,127 LLM papers instead of 29,657 — a 7.2× undercount.
* **Shares, not counts.** Because the corpus grows 4.4×, term trends are plotted as
  the share of annual papers.
* **One row per paper.** The API returns the latest version; the pipeline still
  keeps the highest version per `base_id` defensively.
* **Audit, don't erase.** 19 duplicate normalized titles and 1,813 author
  spelling-variant groups are reported, not silently deleted.
* **Mean and median.** The median paper moved from 4 to 5 authors while the mean
  moved from 4.07 to 6.27; both are reported.

## AI use

The only generative AI tool used for the project is **Google Gemini**. The
one-page statement lists the tasks, the verification steps and the group's
responsibility: [`docs/Group10_AI_use_statement.pdf`](docs/Group10_AI_use_statement.pdf).

## Licence and attribution

arXiv metadata are released under **CC0**. The raw XML pages are not included in
this repository or in the code zip. Derived tables and figures may be re-used with
attribution to arXiv and to this project. See `docs/PROVENANCE.md` for the exact
snapshot and checksums.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError: data/arxiv_cs_cl_clean.parquet` | Run notebooks 01 and 02, or place the parquet in `data/` |
| `ModuleNotFoundError: pyarrow` | `python -m pip install -r requirements.txt` |
| Streamlit command not found | `python -m streamlit run dashboard/app.py` |
| Jupyter command not found | `python -m jupyter lab` (or use VS Code) |
| API timeout during extraction | The extractor retries with backoff; resume with the same command, existing months are skipped |
| Dashboard shows an old figure | Clear the Streamlit cache (`C` in the app) or restart the server |

## Contact

Group 10, Master 2 Data Science & NLP, Saad Dahlab University – Blida 1.  
Submission: **Saturday 12 December 2026, 12:00 noon**, subject
`DEAV Project - Group 10`.
