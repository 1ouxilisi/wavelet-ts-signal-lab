"""Re-download the source series. The repo ships a frozen copy, so this is optional.

    python scripts/fetch_data.py

FRED writes '.' for market holidays; wavelab.data.load_fred_csv drops those rows.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
OUT = Path(__file__).resolve().parents[1] / "data" / "SP500.csv"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=30) as resp:
        payload = resp.read()
    OUT.write_bytes(payload)
    print(f"wrote {OUT} ({len(payload):,} bytes)")


if __name__ == "__main__":
    main()
