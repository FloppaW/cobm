r"""Coupled Order Book Waves.

For each market i we evolve a signed depth field u_i(t, x) on the price axis x in [0, 1]
(bids > 0 below the mid, asks < 0 above it).  The mid price m_i(t) is the +/- zero
crossing of u_i, so prices are *emergent* from book dynamics.

    d_t u_i + V_i(t) g_i(x) d_x u_i = w_i
    d_t w_i = c_i^2 d_xx D_i - gamma_i w_i - omega_i^2 D_i,   D_i = u_i - S_i(x - m_i)
              + sigma_i eta_i(t) g_i(x) + sigma_bg xi_i(t, x)

    g_i(x)  = exp(-(x - m_i)^2 / 2 l^2)                     (touch-localised kernel)
    eta     ~ N(0, C_noise) white in time                   (correlated order flow)
    V_i     = alpha * sum_j K_ij e_j + lambda * a_i (M0 - sum_k m_k)
    d_t e_j = (mdot_j^own - e_j) / tau_arb                  (arbitrage-lagged innovations)

Channel 1 (waves): c^2 d_xx spreads liquidity shocks across price levels, damped by gamma.
Channel 2 (memory): omega^2 pulls the book back to its calibrated shape S_i, re-centred on
the *current* mid, so impact is permanent but the book's profile heals.
Channel 3 (coupling): when market j's mid moves on its own (mdot^own = mdot - V_j, i.e.
innovations, not echoes), arbitrageurs transport market i's book near its touch at
velocity alpha K_ij e_j.  For mutually exclusive (negRisk) outcomes K is structural:
K_ij = -m_i / sum_{k != j} m_k  (probability mass redistributes pro rata), and a
constraint force keeps sum_k m_k at its initial value M0.
Channel 4 (correlated flow): eta is drawn with correlation C_noise.

Time unit: hours.  Price unit: probability (dollars per share).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

N_GRID = 401
X = np.linspace(0.0, 1.0, N_GRID)
DX = X[1] - X[0]
BG_STEP = 8
X_KNOTS = X[::BG_STEP]


# ----------------------------------------------------------------------------- book -> field
def gaussian_smooth(y: np.ndarray, bw: float, dx: float = DX) -> np.ndarray:
    half = int(np.ceil(4 * bw / dx))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) * dx / bw) ** 2)
    k /= k.sum()
    pad = np.pad(y, half, mode="edge")
    return np.convolve(pad, k, mode="valid")


def book_to_field(bids: np.ndarray, asks: np.ndarray, bw: float = 0.006) -> tuple[np.ndarray, float]:
    """Signed, log-compressed, smoothed depth density.  Returns (u on X, scale used)."""
    sizes = np.concatenate([bids[:, 1], asks[:, 1]]) if len(bids) + len(asks) else np.array([1.0])
    s_ref = max(float(np.median(sizes)), 1.0)
    B = np.zeros(N_GRID)
    A = np.zeros(N_GRID)
    for arr, acc in ((bids, B), (asks, A)):
        if len(arr):
            idx = np.clip(np.rint(arr[:, 0] / DX).astype(int), 0, N_GRID - 1)
            np.add.at(acc, idx, arr[:, 1])
    u = np.log1p(B / s_ref) - np.log1p(A / s_ref)
    u = gaussian_smooth(u, bw)
    scale = float(np.abs(u).max()) or 1.0
    return u / scale, s_ref


def find_mid(u: np.ndarray, prev: float, window: float = 0.08) -> float:
    """+/- zero crossing of u closest to prev (linear interpolation)."""
    s = np.signbit(u)                      # True where u < 0
    k = np.nonzero(~s[:-1] & s[1:])[0]     # u[k] >= 0 > u[k+1]
    if len(k) == 0:
        return prev
    xc = X[k] + DX * u[k] / (u[k] - u[k + 1])
    j = np.argmin(np.abs(xc - prev))
    return float(xc[j]) if abs(xc[j] - prev) < window else prev


def shape_from_field(u0: np.ndarray, m0: float, ny: int = 801) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrium profile S(y) relative to the mid, y = x - m0 in [-1, 1]."""
    y = np.linspace(-1.0, 1.0, ny)
    S = np.interp(y + m0, X, u0)  # np.interp clamps at book edges
    return y, S


# ----------------------------------------------------------------------------- parameters
@dataclass
class Params:
    c: np.ndarray            # wave speed (price / hour), per market  (defaults set in calibrate.py)
    gamma: np.ndarray        # damping (1/hour)
    omega: np.ndarray        # shape-restoring frequency (1/hour)
    sigma: np.ndarray        # order-flow forcing amplitude
    sigma_bg: float = 0.02   # background liquidity noise
    ell: float = 0.012       # touch kernel width (price)
    alpha: float = 1.0       # coupling strength multiplier
    tau_arb: float = 0.08    # arbitrage lag (hours)
    lam: float = 2.0         # sum-constraint rate (1/hour), negRisk only
    dt: float = 0.005        # time step (hours) = 18 s

    def to_json(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}


@dataclass
class System:
    labels: list[str]
    u0: np.ndarray            # (M, N) initial fields
    m0: np.ndarray            # (M,) initial mids
    S_y: np.ndarray           # (ny,)
    S: np.ndarray             # (M, ny) equilibrium shapes
    neg_risk: bool
    K_static: np.ndarray      # (M, M) empirical coupling (used when not neg_risk)
    C_noise: np.ndarray       # (M, M) order-flow correlation
    params: Params
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @property
    def M(self) -> int:
        return len(self.labels)

    def coupling(self, m: np.ndarray) -> np.ndarray:
        if not self.neg_risk:
            return self.K_static
        M = self.M
        tot = m.sum()
        K = np.empty((M, M))
        for j in range(M):
            K[:, j] = -m / max(tot - m[j], 1e-6)
        np.fill_diagonal(K, 0.0)
        return K

    # ------------------------------------------------------------------------- integrator
    def simulate(self, hours: float, record_every: int = 20, shocks: list[tuple] | None = None,
                 coupled: bool = True, seed: int | None = None) -> dict:
        """Run the SDE/PDE system.  shocks: list of (t_hours, market, price, amplitude).

        Returns dict with t (R,), mids (R, M), frames (R, M, N) of u.
        """
        p = self.params
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        M, N, dt = self.M, N_GRID, p.dt
        u = self.u0.copy()
        w = np.zeros_like(u)
        m = self.m0.copy()
        M0 = m.sum()
        e = np.zeros(M)
        V = np.zeros(M)
        L = np.linalg.cholesky(self.C_noise + 1e-9 * np.eye(M))
        c2 = (p.c ** 2)[:, None]
        om2 = (p.omega ** 2)[:, None]
        steps = int(round(hours / dt))
        shocks = sorted(shocks or [], key=lambda s: s[0])
        si = 0
        ts, mids, frames = [], [], []

        for n in range(steps + 1):
            if n % record_every == 0:
                ts.append(n * dt)
                mids.append(m.copy())
                frames.append(u.astype(np.float32))
            if n == steps:
                break
            g = np.exp(-0.5 * ((X[None, :] - m[:, None]) / p.ell) ** 2)
            # shape target re-centred on current mid
            target = np.stack([np.interp(X - m[i], self.S_y, self.S[i]) for i in range(M)])
            dev = u - target                                     # waves live on the deviation
            lap = np.empty_like(u)
            lap[:, 1:-1] = (dev[:, 2:] - 2 * dev[:, 1:-1] + dev[:, :-2]) / DX ** 2
            lap[:, 0] = (dev[:, 1] - dev[:, 0]) / DX ** 2       # Neumann
            lap[:, -1] = (dev[:, -2] - dev[:, -1]) / DX ** 2
            eta = L @ rng.standard_normal(M)
            # smooth background noise: unit-variance knots every BG_STEP cells, linearly interpolated
            xi = np.stack([np.interp(X, X_KNOTS, k) for k in rng.standard_normal((M, len(X_KNOTS)))])
            w += dt * (c2 * lap - p.gamma[:, None] * w - om2 * dev)
            w += np.sqrt(dt) * (p.sigma[:, None] * eta[:, None] * g + p.sigma_bg * xi)
            while si < len(shocks) and shocks[si][0] <= n * dt:
                _, i, px, amp = shocks[si]
                w[i] += amp * np.exp(-0.5 * ((X - px) / p.ell) ** 2)  # impulse
                si += 1
            # coupling transport (upwind)
            if coupled and M > 1:
                K = self.coupling(m)
                V = p.alpha * (K @ e)
                if self.neg_risk and p.lam > 0:
                    V += p.lam * (m / m.sum()) * (M0 - m.sum())
                V = np.clip(V, -0.5 * DX / dt, 0.5 * DX / dt)
            else:
                V = np.zeros(M)
            dfwd = np.zeros_like(u); dfwd[:, :-1] = (u[:, 1:] - u[:, :-1]) / DX
            dbwd = np.zeros_like(u); dbwd[:, 1:] = (u[:, 1:] - u[:, :-1]) / DX
            grad = np.where(V[:, None] > 0, dbwd, dfwd)
            u = u + dt * w - dt * V[:, None] * g * grad
            m_new = np.array([find_mid(u[i], m[i]) for i in range(M)])
            mdot_own = (m_new - m) / dt - V
            e += (dt / p.tau_arb) * (mdot_own - e)
            m = m_new

        return {"t": np.array(ts), "mids": np.array(mids), "frames": np.array(frames)}
