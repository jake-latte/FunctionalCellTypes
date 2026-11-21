"""The headline numbers of every done setting of a linear-variants ROOT, as CSV
(`fct.linear_variants_view.summary_row`, the rows of the notebook's summary table).

    uv run python scripts/linear_variants_summary.py ROOT OUT.csv [--rtol 0.1] [--n-held-out 2048]

The defaults are the notebook's, so the numbers are the notebook's; the samples' reductions are
read from (or written to) each setting's analysis/linear_variants.pt cache.
"""

import argparse
import csv
from pathlib import Path

from fct import linear_variants_view as vv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rtol", type=float, default=0.1)
    parser.add_argument("--n-held-out", type=int, default=vv.N_HELD_OUT)
    args = parser.parse_args()
    rows = [
        vv.summary_row(vv.analyse(s, args.rtol, n_held_out=args.n_held_out))
        for settings in vv.done_by_task(args.root).values()
        for s in settings
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
