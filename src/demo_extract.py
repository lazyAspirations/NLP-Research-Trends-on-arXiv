"""Small live demo for Part 1: query the arXiv API for a few records.

The script only reads from the API; it never writes to ``raw/``.  It is used
during the presentation to show the same code path as the full extraction:

    python src/demo_extract.py --records 5

The 3.2 s pause is applied after the request, as in the extraction notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_arxiv import (  # noqa: E402
    BASE_URL,
    build_query,
    fetch_xml_page,
    get_total_results,
    parse_entries,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch a few arXiv cs.CL records for a live demo.")
    parser.add_argument("--records", type=int, default=5, help="number of records to fetch (max 20)")
    parser.add_argument("--category", default="cs.CL")
    parser.add_argument("--start", default="202401010000", help="submittedDate start, YYYYMMDDHHMM")
    parser.add_argument("--end", default="202401072359", help="submittedDate end, YYYYMMDDHHMM")
    parser.add_argument("--pause-seconds", type=float, default=3.2)
    args = parser.parse_args()

    n_records = max(1, min(args.records, 20))
    query = build_query(args.category, args.start, args.end)

    print("Endpoint :", BASE_URL)
    print("Query    :", query)
    print("Request  :", f"{n_records} record(s), sorted by submission date")
    print("Pause    :", f"{max(args.pause_seconds, 3.0):.1f} s after the request\n")

    xml_text = fetch_xml_page(query, start=0, max_results=n_records, pause_seconds=args.pause_seconds)
    total = get_total_results(xml_text)
    records = parse_entries(xml_text)

    print(f"API total for this window: {total:,} records")
    print(f"Received in this page     : {len(records)} record(s)")

    for index, record in enumerate(records, start=1):
        title = record["title"]
        if len(title) > 90:
            title = title[:87] + "..."
        print(f"\n[{index}] {record['id']}")
        print(f"    {title}")
        print(
            f"    primary={record['primary_category']}  "
            f"authors={record['num_authors']}  published={record['published']}"
        )


if __name__ == "__main__":
    main()
