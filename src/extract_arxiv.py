"""Extraction of arXiv cs.CL metadata, 2019-2025.

The arXiv API returns at most 2,000 records per request and 30,000 in total.
The extraction therefore proceeds by monthly date windows, page by page, with a
pause of at least 3 seconds between requests.  Every raw XML page is kept in
``raw/`` so that parsing can be reproduced without contacting the API again.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_URL = "http://export.arxiv.org/api/query"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


def build_query(category: str = "cs.CL", start_dt: str = "202401010000", end_dt: str = "202401312359") -> str:
    """Build the arXiv API search query for one date window."""
    return f"cat:{category} AND submittedDate:[{start_dt} TO {end_dt}]"


def _is_arxiv_api_error_feed(xml_text: str) -> str | None:
    """Detect arXiv API error XML payloads returned with HTTP 200."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return f"Malformed XML response: {exc}"

    entries = root.findall("atom:entry", NS)
    if len(entries) == 1:
        entry_id = (entries[0].findtext("atom:id", default="", namespaces=NS) or "").strip()
        title = (entries[0].findtext("atom:title", default="", namespaces=NS) or "").strip()
        if "arxiv.org/api/errors" in entry_id or title.lower() == "error":
            summary = (entries[0].findtext("atom:summary", default="", namespaces=NS) or "").strip()
            return summary or "Unknown arXiv API error"
    return None


def fetch_xml_page(
    search_query: str,
    start: int = 0,
    max_results: int = 500,
    pause_seconds: float = 3.2,
    retries: int = 4,
) -> str:
    """Fetch one XML page with retries and a polite pause after success."""
    params = {
        "search_query": search_query,
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "ascending",
    }
    url = f"{BASE_URL}?{urllib.parse.urlencode(params)}"
    headers = {"User-Agent": "DEAV-Project3-Group10/1.0 (cs.CL NLP Trends Study)"}

    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=45) as response:
                xml_text = response.read().decode("utf-8")

            api_error = _is_arxiv_api_error_feed(xml_text)
            if api_error:
                raise RuntimeError(f"arXiv API returned error feed: {api_error}")

            time.sleep(max(pause_seconds, 3.0))
            return xml_text
        except urllib.error.HTTPError as exc:
            wait_seconds = max(pause_seconds, 3.0) * (attempt + (2 if exc.code in (429, 503) else 0))
            if attempt == retries:
                raise RuntimeError(f"HTTP {exc.code} after {retries} attempts for {url}: {exc}") from exc
            time.sleep(wait_seconds)
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed after {retries} attempts for {url}: {exc}") from exc
            time.sleep(max(pause_seconds, 3.0) * attempt)

    raise RuntimeError("Unreachable state in fetch_xml_page")


def get_total_results(xml_text: str) -> int:
    root = ET.fromstring(xml_text)
    total_text = root.findtext("opensearch:totalResults", default="0", namespaces=NS)
    return int(total_text) if total_text and total_text.isdigit() else 0


def parse_entries(xml_text: str) -> list[dict]:
    """Parse one Atom XML page into a list of paper records."""
    root = ET.fromstring(xml_text)
    rows: list[dict] = []

    for entry in root.findall("atom:entry", NS):
        arxiv_id = (entry.findtext("atom:id", default="", namespaces=NS) or "").strip()
        if "arxiv.org/api/errors" in arxiv_id:
            continue

        title = " ".join((entry.findtext("atom:title", default="", namespaces=NS) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=NS) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=NS) or "").strip()
        updated = (entry.findtext("atom:updated", default="", namespaces=NS) or "").strip()

        authors = [
            " ".join((author.findtext("atom:name", default="", namespaces=NS) or "").split())
            for author in entry.findall("atom:author", NS)
        ]
        authors = [author for author in authors if author]

        primary_el = entry.find("arxiv:primary_category", NS)
        primary_category = primary_el.attrib.get("term", "").strip() if primary_el is not None else ""

        all_categories: list[str] = []
        seen_categories: set[str] = set()
        for category in entry.findall("atom:category", NS):
            term = (category.attrib.get("term") or "").strip()
            if term and term not in seen_categories:
                seen_categories.add(term)
                all_categories.append(term)

        cross_categories = [category for category in all_categories if category != primary_category]

        rows.append(
            {
                "id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "published": published,
                "updated": updated,
                "authors": authors,
                "num_authors": len(authors),
                "primary_category": primary_category,
                "cross_categories": cross_categories,
                "all_categories": all_categories,
            }
        )

    return rows


def fetch_window_to_raw(
    raw_dir: Path,
    window_label: str,
    start_dt: str,
    end_dt: str,
    category: str = "cs.CL",
    page_size: int = 500,
    pause_seconds: float = 3.2,
    skip_existing: bool = False,
) -> list[Path]:
    """Download all pages of one date window and save the raw XML.

    When ``skip_existing`` is true and the first page of the window is already
    on disk, the function returns the existing pages without contacting the
    API.  This makes notebook 01 fast when the raw data are already present.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    start0 = raw_dir / f"{category}_{window_label}_start0.xml"
    if skip_existing and start0.exists():
        return sorted(raw_dir.glob(f"{category}_{window_label}_start*.xml"))

    search_query = build_query(category=category, start_dt=start_dt, end_dt=end_dt)
    saved_files: list[Path] = []

    first_xml = fetch_xml_page(search_query, start=0, max_results=page_size, pause_seconds=pause_seconds)
    total = get_total_results(first_xml)
    p0 = raw_dir / f"{category}_{window_label}_start0.xml"
    p0.write_text(first_xml, encoding="utf-8")
    saved_files.append(p0)

    for start in range(page_size, total, page_size):
        xml_page = fetch_xml_page(search_query, start=start, max_results=page_size, pause_seconds=pause_seconds)
        page_path = raw_dir / f"{category}_{window_label}_start{start}.xml"
        page_path.write_text(xml_page, encoding="utf-8")
        saved_files.append(page_path)

    return saved_files


def fetch_period_monthly(
    raw_dir: Path,
    start_year: int = 2019,
    end_year: int = 2025,
    category: str = "cs.CL",
    page_size: int = 500,
    pause_seconds: float = 3.2,
    skip_existing: bool = True,
) -> list[Path]:
    """Download monthly cs.CL windows across [start_year, end_year] inclusive."""
    all_saved: list[Path] = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            label = f"{year}_{month:02d}"
            start0 = raw_dir / f"{category}_{label}_start0.xml"
            if skip_existing and start0.exists():
                continue
            last_day = calendar.monthrange(year, month)[1]
            start_dt = f"{year}{month:02d}010000"
            end_dt = f"{year}{month:02d}{last_day:02d}2359"
            files = fetch_window_to_raw(
                raw_dir=raw_dir,
                window_label=label,
                start_dt=start_dt,
                end_dt=end_dt,
                category=category,
                page_size=page_size,
                pause_seconds=pause_seconds,
                skip_existing=skip_existing,
            )
            all_saved.extend(files)
    return all_saved


def raw_inventory(raw_dir: Path, pattern: str = "cs.CL_*.xml") -> list[dict]:
    """Return file name, size and SHA-256 for every raw XML page."""
    rows: list[dict] = []
    for path in sorted(raw_dir.glob(pattern)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download arXiv cs.CL metadata by monthly windows.")
    parser.add_argument("--start-year", type=int, default=2019)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--category", default="cs.CL")
    parser.add_argument("--page-size", type=int, default=500)
    parser.add_argument("--pause-seconds", type=float, default=3.2)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "raw"
    saved = fetch_period_monthly(
        raw_dir=raw_dir,
        start_year=args.start_year,
        end_year=args.end_year,
        category=args.category,
        page_size=args.page_size,
        pause_seconds=args.pause_seconds,
        skip_existing=args.skip_existing,
    )
    print(f"Downloaded {len(saved)} new XML page(s) into {raw_dir}")
