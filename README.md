# Coupled Order Book Waves (COBM) for Polymarket

**Live viewer:** https://floppaw.github.io/cobm/ (a snapshot from 8 Dec 2026; regenerate with the command below and copy `output/cobm.html` to `docs/index.html` to update it)

Each outcome's order book is a field $u_i(t,x)$ on the price axis $x\in[0,1]$ that evolves as a damped wave. The fields are coupled across outcomes through arbitrage. Prices are **emergent**: the mid $m_i(t)$ is where $u_i$ crosses zero from bids (positive) to asks (negative).

```
python -m cobm --event ucl-fcb-mnc-2026-12-08 --event nba-2027-champion --open
python -m cobm                      # auto-picks the busiest contested negRisk event
python -m cobm --markets slugA,slugB,slugC   # any set of markets, empirical coupling
```

This writes `output/cobm.html`, a self-contained interactive viewer. Requires `numpy` and `requests`.

## Model

$$\partial_t u_i + V_i(t)\,g_i(x)\,\partial_x u_i = w_i,\qquad D_i = u_i - S_i(x-m_i)$$

$$\partial_t w_i = c^2\partial_{xx}D_i - \gamma w_i - \omega^2 D_i + \sigma_i\,\eta_i(t)\,g_i(x) + \sigma_{bg}\,\xi_i(t,x)$$

$$V_i = \alpha\sum_{j\ne i}K_{ij}e_j + \lambda\frac{m_i}{\sum_k m_k}\Big(M_0-\sum_k m_k\Big),\qquad \tau\,\dot e_j = (\dot m_j - V_j) - e_j$$

| Term | Meaning |
|---|---|
| $u_i$ | signed, log-compressed, smoothed depth from the live CLOB book (bids +, asks −) |
| $c^2\partial_{xx}D_i$, $\gamma$ | liquidity disturbances spread across price levels as damped waves |
| $\omega^2 D_i$ | the book heals toward its calibrated shape $S_i$, re-centred on the **current** mid (so price impact is permanent) |
| $\sigma_i\eta_i g_i$ | order flow at the touch, $g_i=e^{-(x-m_i)^2/2\ell^2}$; $\eta\sim N(0, I+\beta(C_{obs}-I))$ |
| $\sigma_{bg}\xi_i$ | smooth background add/cancel noise across the book |
| $V_i g_i\partial_x u_i$ | arbitrage transport of book $i$ near its touch |
| $K_{ij}$ | negRisk events: $-m_i/\sum_{k\ne j}m_k$ (probability moves pro rata). Other sets: ridge betas of observed returns |
| $e_j$ | lagged **own** mid velocity of $j$ ($\dot m_j - V_j$): arbitrageurs relay innovations, not echoes, so no feedback loop |
| $\lambda$ | keeps $\sum m$ at its initial value (overround preserved) |

Numerics: explicit symplectic Euler, 401 price cells, $\Delta t$ = 0.005 h (18 s), upwind transport, Neumann edges. The same scheme is in `cobm/model.py` (Python) and in the viewer's JavaScript; with the same parameters they give matching 1-hour volatilities.

## Calibration (`cobm/calibrate.py`)

- $S_i$: the snapshot book relative to its mid.
- $\sigma_i$: fixed-point iteration so the **coupled** model's 1-hour mid volatility matches the observed one (10-minute Polymarket price history, 1-hour changes winsorised at 1/99 % to tame jumps). It uses common random numbers, so the iteration converges.
- $C_{obs}$, betas: from aligned 10-minute returns over the last week.
- Defaults: $c$ = 0.06 price/h, $\gamma$ = 6/h, $\omega$ = 3/h, $\ell$ = 0.012, $\tau$ = 5 min, $\lambda$ = 2/h, $\beta$ = 0.3. With $\omega^2/\gamma \gtrsim 1$/h the book heals fast enough that mids are close to a random walk beyond about an hour (4h/1h variance ratio about 0.9). Slower healing (e.g. $\omega$ = 1.2, $\gamma$ = 8) gives strong spurious momentum.

## Viewer

- **Channels**: one live heatmap per outcome (6 simulated hours, price vertical), with the book profile beside it. *Book depth* shows $u$. *Waves only* shows $D=u-S$, the part that actually propagates.
- **Click a channel** to inject buy or sell flow at that price, then watch the wave spread and the other outcomes reprice.
- **Sliders** change every dynamic parameter live. Coupling α = 0 switches arbitrage off.
- **Forecast**: 20 paths × 8 h run in a Web Worker, drawn as fans after the last 48 h of real prices.
- **Validation**: observed vs model 1-hour volatility, and the correlation matrices.

## Known limitations

- Mids are smooth at short horizons. Noise drives $w$ (a velocity), so prices glide instead of ticking; the 1h/6min variance ratio is about 3.5, while for real prices it is about 1.
- For exclusive outcomes, structural coupling with independent per-outcome innovations under-reproduces a dominant common factor. In a football 1X2 market, draw and away are observed at +0.8 correlation; the model gives about 0. Raising β toward 1 helps.
- Markets near resolution or crossing a strike (e.g. a "BTC hits X" ladder rung) have jump-driven volatility that a diffusive book can't match.
- The snapshot is one book. Waves are dynamics *of* the model, not inferred from historical book data. Polymarket's public API serves only the current book, so wave speed and damping are set rather than fitted.
