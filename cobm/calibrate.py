"""Turn live Polymarket data into a calibrated coupled-waves System."""
from __future__ import annotations

import numpy as np

from .model import X, Params, System, book_to_field, find_mid, shape_from_field
from .polymarket import Market


def aligned_returns(markets: list[Market], bar_s: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Common time grid (forward-filled) -> (t, prices (T, M)); returns are diffs."""
    t0 = max(m.history_t.min() for m in markets if len(m.history_t))
    t1 = min(m.history_t.max() for m in markets if len(m.history_t))
    grid = np.arange(t0, t1 + 1, bar_s)
    P = np.empty((len(grid), len(markets)))
    for i, m in enumerate(markets):
        idx = np.clip(np.searchsorted(m.history_t, grid, side="right") - 1, 0, len(m.history_t) - 1)
        P[:, i] = m.history_p[idx]
    return grid, P


def empirical_stats(markets: list[Market], bar_s: int = 600, ridge: float = 1e-3):
    t, P = aligned_returns(markets, bar_s)
    R = np.diff(P, axis=0)
    M = len(markets)
    lag = max(int(round(3600 / bar_s)), 1)               # 1-hour overlapping changes
    H = P[lag:] - P[:-lag]
    lo_q, hi_q = np.percentile(H, [1, 99], axis=0)        # winsorise jumps (e.g. a strike being hit)
    vol = np.clip(H, lo_q, hi_q).std(axis=0)              # price units per sqrt(hour)
    vol_bar = R.std(axis=0) / np.sqrt(bar_s / 3600.0)
    vr = vol / np.maximum(vol_bar, 1e-9)                  # variance-ratio style momentum check
    sd = R.std(axis=0)
    ok = sd > 0
    C = np.eye(M)
    if R.shape[0] > 5 and ok.sum() > 1:
        Cc = np.corrcoef(R[:, ok].T)
        C[np.ix_(ok, ok)] = np.nan_to_num(Cc)
    np.fill_diagonal(C, 1.0)
    # contemporaneous betas: r_i = sum_{j != i} B_ij r_j + e   (ridge)
    B = np.zeros((M, M))
    for i in range(M):
        others = [j for j in range(M) if j != i]
        Xo = R[:, others]
        lam = ridge * np.trace(Xo.T @ Xo) / max(len(others), 1) + 1e-12
        b = np.linalg.solve(Xo.T @ Xo + lam * np.eye(len(others)), Xo.T @ R[:, i])
        B[i, others] = b
    return {"t": t, "P": P, "vol": vol, "vol_bar": vol_bar, "vr": vr, "corr": C, "betas": B}


def _nearest_psd_corr(C: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((C + C.T) / 2)
    C2 = V @ np.diag(np.clip(w, 1e-4, None)) @ V.T
    d = np.sqrt(np.diag(C2))
    return C2 / np.outer(d, d)


def build_system(meta: dict, markets: list[Market], noise_corr_weight: float = 0.3,
                 calibrate_vol: bool = True, calib_hours: float = 6.0, calib_paths: int = 6,
                 calib_passes: int = 4, seed: int = 0) -> tuple[System, dict]:
    M = len(markets)
    fields, mids, scales = [], [], []
    for mk in markets:
        u, s_ref = book_to_field(mk.book_bids, mk.book_asks)
        m0 = find_mid(u, mk.mid, window=0.2)
        fields.append(u); mids.append(m0); scales.append(s_ref)
    u0 = np.array(fields)
    m0 = np.array(mids)
    shapes = [shape_from_field(u0[i], m0[i]) for i in range(M)]
    S_y = shapes[0][0]
    S = np.array([s for _, s in shapes])

    stats = empirical_stats(markets)
    C_emp = stats["corr"]
    C_noise = _nearest_psd_corr(np.eye(M) + noise_corr_weight * (C_emp - np.eye(M)))

    # floor realised vol so dormant markets still breathe a little
    target_vol = np.maximum(stats["vol"], 0.0005)
    params = Params(
        c=np.full(M, 0.06), gamma=np.full(M, 6.0), omega=np.full(M, 3.0),
        sigma=np.full(M, 0.5),
    )
    sysm = System(labels=[mk.label for mk in markets], u0=u0, m0=m0, S_y=S_y, S=S,
                  neg_risk=meta["neg_risk"], K_static=stats["betas"], C_noise=C_noise,
                  params=params, rng=np.random.default_rng(seed))

    calib_log = []
    if calibrate_vol:
        # Match 1-hour mid volatility of the full (coupled) model to the observed one.
        # Vol is ~linear in sigma, so a few multiplicative fixed-point passes suffice.
        # Common random numbers (same seeds every pass) make sigma -> vol smooth, so the
        # multiplicative fixed point converges instead of chasing sampling noise.
        for it in range(calib_passes):
            sims = [sysm.simulate(calib_hours, record_every=20, seed=seed + k) for k in range(calib_paths)]
            dt_rec = sims[0]["t"][1] - sims[0]["t"][0]
            lag = int(round(1.0 / dt_rec))
            ch = np.concatenate([s["mids"][lag:] - s["mids"][:-lag] for s in sims])
            sim_vol = ch.std(axis=0)
            calib_log.append({"iter": it, "sim_vol": sim_vol.tolist(), "target_vol": target_vol.tolist(),
                              "sigma": params.sigma.tolist()})
            ratio = np.clip(target_vol / np.maximum(sim_vol, 1e-6), 0.25, 4.0)
            params.sigma = np.clip(params.sigma * ratio, 1e-3, 50.0)

    info = {
        "empirical": {"vol": stats["vol"].tolist(), "vol_bar": stats["vol_bar"].tolist(), "vr": stats["vr"].tolist(), "corr": C_emp.tolist(), "betas": stats["betas"].tolist(),
                      "t": stats["t"][::3].tolist(), "P": stats["P"][::3].round(4).tolist()},
        "calibration": calib_log,
        "book_scale": scales,
    }
    return sysm, info
