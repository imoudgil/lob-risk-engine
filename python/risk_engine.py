"""Real-time quant risk lab driven by the C++ ``lob_engine`` trade tape.

Components
----------
* :class:`PositionTracker` - average-cost position, cash, realised and mark-to-market PnL for
  every client, fed directly from the engine's trade tape (prices in integer ticks).
* :func:`optimal_hedge_ratio` / :func:`rolling_hedge_ratio` - minimum-variance hedge ratio
  ``h* = rho * sigma_S / sigma_F`` and hedging effectiveness ``R^2 = rho^2``.
* :func:`min_variance_portfolio` - closed-form Markowitz global minimum-variance weights
  ``w = S^-1 1 / (1' S^-1 1)`` with a numerical-conditioning guard (eigenvalue check plus
  Tikhonov ridge), portfolio variance and Sharpe ratio.
* :func:`futures_fair_value` / :class:`BasisMonitor` - continuous-compounding cost-of-carry
  fair value ``F0 = S0 * exp((r - q) * T)`` and a basis / mispricing alert monitor.
* :class:`MarginEngine` - futures-style maintenance-margin breach detection and margin calls.
* :class:`RiskEngine` / :func:`run_risk_on_replay` - wires everything to a ``replay.py`` run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

# Trade-tape columns produced by lob_engine.OrderBook.process_batch.
T_SEQ, T_MAKER, T_TAKER, T_PRICE, T_QTY, T_MAKER_CL, T_TAKER_CL, T_SIDE = range(8)
BUY, SELL = 0, 1


# =============================================================================== positions & PnL
@dataclass
class Position:
    qty: int = 0  # signed contracts
    avg_price: float = 0.0  # average entry price (currency) of the open position
    realized: float = 0.0  # realised PnL (currency)
    cash: float = 0.0  # cumulative cash flow (currency); buys are negative

    def unrealized(self, mark: float, multiplier: float = 1.0) -> float:
        return self.qty * (mark - self.avg_price) * multiplier

    def total_pnl(self, mark: float, multiplier: float = 1.0) -> float:
        return self.realized + self.unrealized(mark, multiplier)


class PositionTracker:
    """Average-cost position keeping per client.

    Accounting identity (checked in tests): ``realized + unrealized == cash + qty * mark``.
    Because every trade has a buyer and a seller, positions and PnL are zero-sum across clients.
    """

    def __init__(self, tick_size: float = 0.01, multiplier: float = 1.0):
        if tick_size <= 0 or multiplier <= 0:
            raise ValueError("tick_size and multiplier must be positive")
        self.tick_size = float(tick_size)
        self.multiplier = float(multiplier)
        self.positions: Dict[int, Position] = {}

    def position(self, client: int) -> Position:
        return self.positions.setdefault(int(client), Position())

    def on_fill(self, client: int, signed_qty: int, price: float) -> None:
        """Apply a fill of ``signed_qty`` contracts (+buy / -sell) at ``price`` (currency)."""
        if signed_qty == 0:
            return
        p = self.position(client)
        m = self.multiplier
        p.cash -= signed_qty * price * m
        if p.qty == 0 or np.sign(p.qty) == np.sign(signed_qty):
            new_qty = p.qty + signed_qty
            p.avg_price = (abs(p.qty) * p.avg_price + abs(signed_qty) * price) / abs(new_qty)
            p.qty = new_qty
            return
        closing = min(abs(p.qty), abs(signed_qty))
        p.realized += closing * (price - p.avg_price) * np.sign(p.qty) * m
        p.qty += signed_qty
        if p.qty == 0:
            p.avg_price = 0.0
        elif np.sign(p.qty) == np.sign(signed_qty):  # flipped through flat
            p.avg_price = price

    def apply_trades(self, trades: np.ndarray) -> None:
        """Consume rows of the C++ trade tape (taker side decides who bought)."""
        if trades.size == 0:
            return
        for row in np.asarray(trades, dtype=np.int64).tolist():
            px = row[T_PRICE] * self.tick_size
            q = row[T_QTY]
            taker_sign = 1 if row[T_SIDE] == BUY else -1
            self.on_fill(row[T_TAKER_CL], taker_sign * q, px)
            self.on_fill(row[T_MAKER_CL], -taker_sign * q, px)

    def mark_to_market(self, mark_ticks: float) -> Dict[int, float]:
        mark = mark_ticks * self.tick_size
        return {c: p.total_pnl(mark, self.multiplier) for c, p in self.positions.items()}

    def net_position(self) -> int:
        return int(sum(p.qty for p in self.positions.values()))


# =============================================================================== hedging
@dataclass(frozen=True)
class HedgeResult:
    hedge_ratio: float  # h* = rho * sigma_S / sigma_F
    correlation: float
    sigma_spot: float
    sigma_futures: float
    effectiveness: float  # R^2 = rho^2 : share of spot variance removed by the hedge


def optimal_hedge_ratio(spot_changes: Sequence[float], futures_changes: Sequence[float]) -> HedgeResult:
    """Minimum-variance hedge ratio from paired price changes (sample moments, ddof=1)."""
    s = np.asarray(spot_changes, dtype=float)
    f = np.asarray(futures_changes, dtype=float)
    if s.shape != f.shape or s.ndim != 1 or s.size < 3:
        raise ValueError("need two 1-D series of equal length >= 3")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(f))):
        raise ValueError("series must be finite")
    sigma_s = float(np.std(s, ddof=1))
    sigma_f = float(np.std(f, ddof=1))
    if sigma_f == 0.0:
        raise ValueError("futures changes have zero variance: hedge ratio undefined")
    if sigma_s == 0.0:
        return HedgeResult(0.0, 0.0, 0.0, sigma_f, 0.0)
    cov = float(np.cov(s, f, ddof=1)[0, 1])
    rho = cov / (sigma_s * sigma_f)
    rho = float(np.clip(rho, -1.0, 1.0))
    return HedgeResult(rho * sigma_s / sigma_f, rho, sigma_s, sigma_f, rho * rho)


def rolling_hedge_ratio(spot_changes: Sequence[float], futures_changes: Sequence[float], window: int):
    """Vectorised rolling h* and R^2 over trailing windows. Returns (h, r2), length n - window + 1.

    Windows where the futures leg has zero variance yield NaN.
    """
    s = np.asarray(spot_changes, dtype=float)
    f = np.asarray(futures_changes, dtype=float)
    if s.shape != f.shape or s.ndim != 1:
        raise ValueError("need two 1-D series of equal length")
    if window < 3 or window > s.size:
        raise ValueError("window must be in [3, len(series)]")
    sw = np.lib.stride_tricks.sliding_window_view(s, window)
    fw = np.lib.stride_tricks.sliding_window_view(f, window)
    sd = sw - sw.mean(axis=1, keepdims=True)
    fd = fw - fw.mean(axis=1, keepdims=True)
    cov = (sd * fd).sum(axis=1)
    vs = (sd * sd).sum(axis=1)
    vf = (fd * fd).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(vf > 0, cov / vf, np.nan)
        r2 = np.where((vf > 0) & (vs > 0), cov * cov / (vs * vf), np.nan)
    return h, np.clip(r2, 0.0, 1.0)


def hedge_contracts(hedge_ratio: float, exposure_units: float, contract_units: float) -> float:
    """Optimal number of futures contracts N* = h* * Q_A / Q_F."""
    if contract_units <= 0:
        raise ValueError("contract_units must be positive")
    return hedge_ratio * exposure_units / contract_units


# =============================================================================== portfolio
@dataclass(frozen=True)
class MinVarianceResult:
    weights: np.ndarray
    variance: float  # w' S w using the *original* covariance
    volatility: float
    expected_return: Optional[float]
    sharpe: Optional[float]
    condition_number: float  # of the original covariance (inf if singular)
    regularized: bool
    ridge: float  # lambda added to the diagonal (0 if none)


def min_variance_portfolio(
    cov: np.ndarray,
    expected_returns: Optional[Sequence[float]] = None,
    risk_free: float = 0.0,
    max_condition: float = 1e10,
) -> MinVarianceResult:
    """Global minimum-variance portfolio ``w = S^-1 1 / (1' S^-1 1)`` (fully invested, shorts allowed).

    Conditioning guard: the covariance must be finite, symmetric and positive semi-definite. If its
    condition number exceeds ``max_condition`` (including singular matrices) a ridge ``lambda * I``
    is added with ``lambda`` chosen so that the regularised condition number equals
    ``max_condition``. The linear system is solved with ``np.linalg.solve`` (never an explicit
    inverse).
    """
    s = np.array(cov, dtype=float, copy=True)
    if s.ndim != 2 or s.shape[0] != s.shape[1] or s.shape[0] == 0:
        raise ValueError("covariance must be a non-empty square matrix")
    if not np.all(np.isfinite(s)):
        raise ValueError("covariance contains non-finite values")
    scale = max(1.0, float(np.max(np.abs(s))))
    if not np.allclose(s, s.T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError("covariance must be symmetric")
    if max_condition <= 1.0:
        raise ValueError("max_condition must be > 1")
    s = 0.5 * (s + s.T)
    eig = np.linalg.eigvalsh(s)
    lo, hi = float(eig[0]), float(eig[-1])
    if hi <= 0.0:
        raise ValueError("covariance has no positive variance")
    if lo < -1e-10 * hi:
        raise ValueError(f"covariance is not positive semi-definite (min eigenvalue {lo:.3e})")
    lo = max(lo, 0.0)
    cond = hi / lo if lo > 0.0 else float("inf")
    ridge = 0.0
    if cond > max_condition:
        ridge = (hi - max_condition * lo) / (max_condition - 1.0)
    n = s.shape[0]
    ones = np.ones(n)
    x = np.linalg.solve(s + ridge * np.eye(n), ones)
    w = x / float(ones @ x)
    var = float(w @ s @ w)
    var = max(var, 0.0)
    vol = float(np.sqrt(var))
    exp_ret = sharpe = None
    if expected_returns is not None:
        mu = np.asarray(expected_returns, dtype=float)
        if mu.shape != (n,):
            raise ValueError("expected_returns must have one entry per asset")
        exp_ret = float(w @ mu)
        sharpe = (exp_ret - risk_free) / vol if vol > 0 else float("nan")
    return MinVarianceResult(w, var, vol, exp_ret, sharpe, cond, ridge > 0.0, ridge)


# =============================================================================== futures basis
def futures_fair_value(spot, r: float, q: float, t_years):
    """Cost-of-carry fair value with continuous compounding: F0 = S0 * exp((r - q) * T)."""
    t = np.asarray(t_years, dtype=float)
    if np.any(t < 0):
        raise ValueError("time to maturity must be non-negative")
    return np.asarray(spot, dtype=float) * np.exp((r - q) * t)


def implied_carry(spot, futures, t_years):
    """Implied net carry (r - q) = ln(F / S) / T."""
    t = np.asarray(t_years, dtype=float)
    if np.any(t <= 0):
        raise ValueError("time to maturity must be positive")
    return np.log(np.asarray(futures, dtype=float) / np.asarray(spot, dtype=float)) / t


@dataclass(frozen=True)
class BasisSnapshot:
    t: float
    spot: float
    futures: float
    fair_value: float
    basis: float  # S - F (Hull's convention: spot minus futures)
    mispricing: float  # F - F0
    mispricing_bps: float
    alert: bool


class BasisMonitor:
    """Tracks futures-vs-fair-value mispricing and raises alerts beyond a bps threshold."""

    def __init__(self, r: float, q: float, threshold_bps: float = 25.0):
        if threshold_bps <= 0:
            raise ValueError("threshold_bps must be positive")
        self.r, self.q, self.threshold_bps = float(r), float(q), float(threshold_bps)
        self.history: List[BasisSnapshot] = []

    def update(self, t: float, spot: float, futures: float, t_years: float) -> BasisSnapshot:
        fair = float(futures_fair_value(spot, self.r, self.q, t_years))
        mis = futures - fair
        bps = 1e4 * mis / fair
        snap = BasisSnapshot(t, spot, futures, fair, spot - futures, mis, bps, abs(bps) > self.threshold_bps)
        self.history.append(snap)
        return snap

    @property
    def alerts(self) -> List[BasisSnapshot]:
        return [h for h in self.history if h.alert]


# =============================================================================== margin
@dataclass(frozen=True)
class MarginAlert:
    t: float
    position: int
    equity: float
    maintenance_requirement: float
    initial_requirement: float
    call_amount: float  # variation margin needed to restore equity to the initial requirement


class MarginEngine:
    """Futures margin account (exchange convention).

    ``equity = deposits + PnL``. A margin call is issued when equity falls *strictly below* the
    maintenance requirement ``|position| * maintenance_per_contract``; the call restores equity to
    the initial requirement ``|position| * initial_per_contract``.
    """

    def __init__(self, initial_per_contract: float, maintenance_per_contract: float, deposit: float):
        if not (0 < maintenance_per_contract <= initial_per_contract):
            raise ValueError("require 0 < maintenance <= initial margin")
        self.initial = float(initial_per_contract)
        self.maintenance = float(maintenance_per_contract)
        self.deposits = float(deposit)
        self.alerts: List[MarginAlert] = []

    def equity(self, pnl: float) -> float:
        return self.deposits + pnl

    def check(self, t: float, position: int, pnl: float, auto_deposit: bool = True) -> Optional[MarginAlert]:
        eq = self.equity(pnl)
        maint = abs(position) * self.maintenance
        init = abs(position) * self.initial
        if position == 0 or eq >= maint:
            return None
        alert = MarginAlert(t, int(position), eq, maint, init, init - eq)
        self.alerts.append(alert)
        if auto_deposit:  # the call is met immediately (variation margin paid in)
            self.deposits += alert.call_amount
        return alert


# =============================================================================== integration
@dataclass
class RiskReport:
    client: int
    pnl: np.ndarray  # per-step mark-to-market PnL of the client
    position: np.ndarray  # per-step signed position
    marks: np.ndarray  # per-step mark price (currency)
    net_position_all_clients: np.ndarray  # must be identically zero
    total_pnl_all_clients: np.ndarray  # must be ~0 (zero-sum)
    hedge: Optional[HedgeResult]
    rolling_hedge: Optional[np.ndarray]
    rolling_r2: Optional[np.ndarray]
    portfolio: Optional[MinVarianceResult]
    basis_alerts: List[BasisSnapshot] = field(default_factory=list)
    margin_alerts: List[MarginAlert] = field(default_factory=list)
    tracker: Optional[PositionTracker] = None


class RiskEngine:
    """Streams engine batches into positions, MTM PnL, margin and basis monitors."""

    def __init__(
        self,
        tick_size: float,
        client: int,
        multiplier: float = 1.0,
        initial_margin: float = 50.0,
        maintenance_margin: float = 40.0,
        deposit: float = 1_000.0,
        r: float = 0.05,
        q: float = 0.02,
        horizon_years: float = 0.25,
        basis_threshold_bps: float = 25.0,
    ):
        self.tracker = PositionTracker(tick_size, multiplier)
        self.client = int(client)
        self.margin = MarginEngine(initial_margin, maintenance_margin, deposit)
        self.basis = BasisMonitor(r, q, basis_threshold_bps)
        self.horizon = float(horizon_years)
        self.tick = float(tick_size)

    def time_to_expiry(self, t: int, n_steps: int) -> float:
        return self.horizon * max(n_steps - t, 1) / n_steps

    def on_step(self, t: int, t_years: float, trades: np.ndarray, mark_ticks: float, spot: float):
        """Process one replay step. ``mark_ticks`` is the futures (book) mid, ``spot`` in currency."""
        self.tracker.apply_trades(trades)
        pos = self.tracker.position(self.client)
        mark = mark_ticks * self.tick
        pnl = pos.total_pnl(mark, self.tracker.multiplier)
        self.margin.check(t, pos.qty, pnl)
        self.basis.update(t, spot, mark, t_years)
        return pos.qty, pnl


def run_risk_on_replay(replay, client: int = 1, hedge_window: int = 50, **engine_kwargs) -> RiskReport:
    """Drive :class:`RiskEngine` with a :class:`replay.ReplayResult`."""
    cfg = replay.config
    steps = cfg.steps
    engine = RiskEngine(cfg.tick_size, client, **engine_kwargs)
    trades = replay.trades
    step_col = trades[:, -1] if trades.size else np.empty(0, dtype=np.int64)
    bounds = np.searchsorted(step_col, np.arange(steps + 1))
    # forward-fill the mid (fall back to the latent value before the book has two sides)
    mid = replay.mid_ticks.copy()
    last = float(replay.fair_ticks[0])
    for i in range(steps):
        if np.isnan(mid[i]):
            mid[i] = last
        last = mid[i]
    # The replayed book is the futures contract; its latent fair value is the *futures* fair value,
    # so the implied spot is backed out with the cost-of-carry model: S = F0 * exp(-(r - q) * T).
    t_years = np.array([engine.time_to_expiry(t, steps) for t in range(steps)])
    spot = replay.fair_ticks * cfg.tick_size * np.exp(-(engine.basis.r - engine.basis.q) * t_years)
    pnl = np.empty(steps)
    pos = np.empty(steps, dtype=np.int64)
    net = np.empty(steps, dtype=np.int64)
    total = np.empty(steps)
    for t in range(steps):
        q, p = engine.on_step(t, t_years[t], trades[bounds[t] : bounds[t + 1]], mid[t], spot[t])
        pos[t], pnl[t] = q, p
        net[t] = engine.tracker.net_position()
        total[t] = sum(engine.tracker.mark_to_market(mid[t]).values())

    spot_chg = np.diff(spot)
    fut_chg = np.diff(mid) * cfg.tick_size
    hedge = roll_h = roll_r2 = None
    if spot_chg.size >= 3 and np.std(fut_chg) > 0:
        hedge = optimal_hedge_ratio(spot_chg, fut_chg)
        if spot_chg.size >= hedge_window:
            roll_h, roll_r2 = rolling_hedge_ratio(spot_chg, fut_chg, hedge_window)
    # Min-variance mix of (spot, futures, client strategy PnL) step returns.
    portfolio = None
    strat = np.diff(pnl)
    if strat.size >= 3:
        rets = np.vstack([spot_chg, fut_chg, strat])
        cov = np.cov(rets)
        if np.all(np.isfinite(cov)) and np.max(np.diag(cov)) > 0:
            portfolio = min_variance_portfolio(cov, expected_returns=rets.mean(axis=1))
    return RiskReport(
        client=client,
        pnl=pnl,
        position=pos,
        marks=mid * cfg.tick_size,
        net_position_all_clients=net,
        total_pnl_all_clients=total,
        hedge=hedge,
        rolling_hedge=roll_h,
        rolling_r2=roll_r2,
        portfolio=portfolio,
        basis_alerts=engine.basis.alerts,
        margin_alerts=list(engine.margin.alerts),
        tracker=engine.tracker,
    )
