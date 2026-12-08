"""CLI:  python -m cobm --event <slug> [--event <slug> ...] [--markets a,b,c] [--out file.html]

Fetches live Polymarket books + price history, calibrates the coupled-waves model for
each event, and writes one self-contained interactive HTML viewer.
"""
from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

import numpy as np

from .calibrate import build_system
from .export import system_to_json, write_viewer
from .polymarket import load_markets


def main() -> None:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="cobm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", action="append", default=[], help="Polymarket event slug (repeatable)")
    ap.add_argument("--markets", action="append", default=[],
                    help="comma-separated market slugs modelled together as one custom set (repeatable)")
    ap.add_argument("--max-markets", type=int, default=8)
    ap.add_argument("--noise-corr", type=float, default=0.3, help="weight of observed correlation in order-flow noise")
    ap.add_argument("--out", type=Path, default=Path("output/cobm.html"))
    ap.add_argument("--json", type=Path, help="also dump the calibrated payload as JSON")
    ap.add_argument("--open", action="store_true", help="open the viewer in a browser")
    args = ap.parse_args()

    jobs = [("event", e) for e in args.event] + [("markets", m) for m in args.markets]
    if not jobs:
        jobs = [("event", None)]  # auto-pick the busiest contested negRisk event

    payloads = []
    for kind, spec in jobs:
        if kind == "event":
            meta, mk = load_markets(event_slug=spec, max_markets=args.max_markets)
        else:
            meta, mk = load_markets(market_slugs=spec.split(","), max_markets=args.max_markets)
        print(f"[{meta['slug']}] {meta['title']}: {len(mk)} markets, negRisk={meta['neg_risk']}")
        sysm, info = build_system(meta, mk, noise_corr_weight=args.noise_corr)
        for lab, m0, v, s in zip(sysm.labels, sysm.m0, info["empirical"]["vol"], sysm.params.sigma):
            print(f"    {lab[:32]:32s} mid={m0:.4f}  1h vol={v:.4f}  sigma={s:.3f}")
        payloads.append(system_to_json(meta, mk, sysm, info, args.noise_corr))

    out = write_viewer(payloads, args.out)
    print(f"wrote {out.resolve()}")
    if args.json:
        args.json.write_text(json.dumps(payloads), encoding="utf-8")
    if args.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
