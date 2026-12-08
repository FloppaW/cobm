"""Serialise calibrated systems into the interactive HTML viewer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model import X, System
from .polymarket import Market

TEMPLATE = Path(__file__).with_name("viewer.html")


def _r(a, nd=4):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def system_to_json(meta: dict, markets: list[Market], sysm: System, info: dict, noise_corr: float = 0.3) -> dict:
    emp = info["empirical"]
    return {
        "meta": meta,
        "labels": sysm.labels,
        "questions": [m.question for m in markets],
        "slugs": [m.slug for m in markets],
        "volume24h": [round(m.volume24h) for m in markets],
        "best_bid": [m.best_bid for m in markets],
        "best_ask": [m.best_ask for m in markets],
        "n_grid": len(X),
        "u0": _r(sysm.u0),
        "m0": _r(sysm.m0, 5),
        "S_y": [float(sysm.S_y[0]), float(sysm.S_y[-1]), len(sysm.S_y)],
        "S": _r(sysm.S),
        "neg_risk": sysm.neg_risk,
        "K_static": _r(sysm.K_static, 3),
        "C_emp": _r(emp["corr"], 3),
        "params": sysm.params.to_json(),
        "emp_vol": _r(emp["vol"], 5),
        "emp_vr": _r(emp["vr"], 2),
        "hist_t": [int(t) for t in emp["t"]],
        "hist_p": _r(emp["P"], 4),
        "calibration": info["calibration"],
        "noise_corr": noise_corr,
    }


def write_viewer(payloads: list[dict], out: Path) -> Path:
    html = TEMPLATE.read_text(encoding="utf-8")
    blob = json.dumps({"events": payloads}, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__COBM_DATA__*/null", blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
