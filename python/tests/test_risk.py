"""Quantitative verification of risk_engine.py against hand-derived closed-form solutions, plus an
end-to-end integration test: replay.py -> compiled C++ lob_engine -> risk_engine.py."""

import math

import numpy as np
import pytest

import replay
import risk_engine as re


# ============================================================================ futures & basis
def test_futures_fair_value_matches_cost_of_carry_closed_form():
    # F0 = S0 e^{(r-q)T} = 100 e^{0.015}
    assert re.futures_fair_value(100.0, 0.05, 0.02, 0.5) == pytest.approx(101.51130646157189, rel=1e-14)
    # vectorised, and T = 0 gives F0 = S0
    f = re.futures_fair_value(np.array([50.0, 100.0, 200.0]), 0.04, 0.01, np.array([0.0, 1.0, 2.0]))
    assert np.allclose(f, [50.0, 100.0 * math.exp(0.03), 200.0 * math.exp(0.06)], rtol=1e-14)
    with pytest.raises(ValueError):
        re.futures_fair_value(100.0, 0.05, 0.0, -0.1)


def test_implied_carry_round_trips_fair_value():
    f = re.futures_fair_value(250.0, 0.045, 0.015, 0.75)
    assert re.implied_carry(250.0, f, 0.75) == pytest.approx(0.03, abs=1e-14)


def test_basis_monitor_flags_only_mispricings_beyond_threshold():
    mon = re.BasisMonitor(r=0.05, q=0.02, threshold_bps=10.0)
    fair = 100.0 * math.exp(0.03 * 0.25)
    calm = mon.update(0, 100.0, fair * (1 + 5e-4), 0.25)  # +5 bps
    rich = mon.update(1, 100.0, fair * (1 + 2e-3), 0.25)  # +20 bps
    cheap = mon.update(2, 100.0, fair * (1 - 1.5e-3), 0.25)  # -15 bps
    assert calm.mispricing_bps == pytest.approx(5.0, rel=1e-9) and not calm.alert
    assert rich.alert and cheap.alert
    assert cheap.basis == pytest.approx(100.0 - fair * (1 - 1.5e-3))
    assert [a.t for a in mon.alerts] == [1, 2]


# ============================================================================ hedging
def test_hedge_ratio_perfect_linear_relationship():
    df = np.array([0.5, -1.0, 2.0, 0.25, -0.75, 1.5])
    res = re.optimal_hedge_ratio(2.0 * df, df)  # dS = 2 dF exactly
    assert res.hedge_ratio == pytest.approx(2.0)
    assert res.correlation == pytest.approx(1.0)
    assert res.effectiveness == pytest.approx(1.0)


def test_hedge_ratio_matches_hand_derived_sample_moments():
    # dS = [1,-1,2,0], dF = [1,0,1,-1]
    # Sxy = 2.5, Sxx(F) = 2.75, Syy(S) = 5  (sums of cross deviations, ddof cancels)
    # h* = 2.5 / 2.75 = 10/11 ; rho = 2.5 / sqrt(5 * 2.75) ; R^2 = rho^2 = 5/11
    res = re.optimal_hedge_ratio([1.0, -1.0, 2.0, 0.0], [1.0, 0.0, 1.0, -1.0])
    assert res.hedge_ratio == pytest.approx(10.0 / 11.0, rel=1e-12)
    assert res.correlation == pytest.approx(2.5 / math.sqrt(13.75), rel=1e-12)
    assert res.effectiveness == pytest.approx(5.0 / 11.0, rel=1e-12)
    assert res.sigma_spot == pytest.approx(math.sqrt(5.0 / 3.0), rel=1e-12)
    assert res.sigma_futures == pytest.approx(math.sqrt(2.75 / 3.0), rel=1e-12)
    # h* = rho * sigma_S / sigma_F identity
    assert res.hedge_ratio == pytest.approx(res.correlation * res.sigma_spot / res.sigma_futures)


def test_hedge_contracts_matches_textbook_example():
    # Hull, "Options, Futures & Other Derivatives": h* = 0.78, 2,000,000 gal, 42,000 gal/contract
    assert re.hedge_contracts(0.78, 2_000_000, 42_000) == pytest.approx(37.142857142857, rel=1e-12)


def test_hedge_ratio_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        re.optimal_hedge_ratio([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])  # zero futures variance
    with pytest.raises(ValueError):
        re.optimal_hedge_ratio([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        re.optimal_hedge_ratio([1.0, np.nan, 3.0], [1.0, 2.0, 3.0])


def test_rolling_hedge_ratio_equals_per_window_computation():
    rng = np.random.default_rng(11)
    f = rng.standard_normal(200)
    s = 0.8 * f + 0.3 * rng.standard_normal(200)
    h, r2 = re.rolling_hedge_ratio(s, f, 30)
    assert h.shape == r2.shape == (171,)
    for i in (0, 57, 170):
        ref = re.optimal_hedge_ratio(s[i : i + 30], f[i : i + 30])
        assert h[i] == pytest.approx(ref.hedge_ratio, rel=1e-10)
        assert r2[i] == pytest.approx(ref.effectiveness, rel=1e-10)
    flat = re.rolling_hedge_ratio(np.arange(10.0), np.ones(10), 5)[0]
    assert np.all(np.isnan(flat))  # zero futures variance -> undefined, not inf


# ============================================================================ portfolio
def test_two_asset_min_variance_matches_closed_form():
    s1, s2, rho = 0.2, 0.3, 0.25
    s12 = rho * s1 * s2  # 0.015
    cov = np.array([[s1**2, s12], [s12, s2**2]])
    res = re.min_variance_portfolio(cov)
    w1 = (s2**2 - s12) / (s1**2 + s2**2 - 2 * s12)  # = 0.75
    assert np.allclose(res.weights, [w1, 1 - w1], rtol=1e-12)
    assert np.allclose(res.weights, [0.75, 0.25], rtol=1e-12)
    var_closed = (s1**2 * s2**2 - s12**2) / (s1**2 + s2**2 - 2 * s12)  # 1 / (1' S^-1 1)
    assert res.variance == pytest.approx(var_closed, rel=1e-12)
    assert res.variance == pytest.approx(0.03375, rel=1e-12)
    assert not res.regularized and res.ridge == 0.0


def test_min_variance_sharpe_ratio():
    cov = np.array([[0.04, 0.015], [0.015, 0.09]])
    res = re.min_variance_portfolio(cov, expected_returns=[0.08, 0.12], risk_free=0.02)
    assert res.expected_return == pytest.approx(0.09, rel=1e-12)
    assert res.sharpe == pytest.approx(0.07 / math.sqrt(0.03375), rel=1e-12)


def test_diagonal_covariance_gives_inverse_variance_weights():
    var = np.array([0.01, 0.04, 0.09, 0.16])
    res = re.min_variance_portfolio(np.diag(var))
    expected = (1 / var) / np.sum(1 / var)
    assert np.allclose(res.weights, expected, rtol=1e-12)
    assert res.variance == pytest.approx(1 / np.sum(1 / var), rel=1e-12)


def test_min_variance_is_the_minimum_over_the_budget_constraint():
    rng = np.random.default_rng(5)
    a = rng.standard_normal((6, 6))
    cov = a @ a.T + 0.1 * np.eye(6)
    res = re.min_variance_portfolio(cov)
    assert res.weights.sum() == pytest.approx(1.0, abs=1e-12)
    # Lagrange condition: S w = lambda 1 (gradient parallel to the budget constraint)
    g = cov @ res.weights
    assert np.allclose(g, g[0], rtol=1e-9)
    for _ in range(50):  # any perturbation within the budget plane increases variance
        d = rng.standard_normal(6)
        d -= d.mean()
        w = res.weights + 1e-3 * d
        assert w @ cov @ w >= res.variance - 1e-15


def test_singular_covariance_is_regularized_not_inverted():
    res = re.min_variance_portfolio(np.array([[1.0, 1.0], [1.0, 1.0]]))
    assert res.regularized and res.ridge > 0
    assert math.isinf(res.condition_number)
    assert np.all(np.isfinite(res.weights))
    assert np.allclose(res.weights, [0.5, 0.5], rtol=1e-9)
    assert res.variance == pytest.approx(1.0, rel=1e-9)


def test_ill_conditioned_covariance_triggers_ridge_guard():
    cov = np.diag([1.0, 1e-12])
    res = re.min_variance_portfolio(cov, max_condition=1e8)
    assert res.condition_number == pytest.approx(1e12)
    assert res.regularized
    lam = res.ridge
    assert (1.0 + lam) / (1e-12 + lam) == pytest.approx(1e8, rel=1e-9)  # guard hits the target
    assert np.all(np.isfinite(res.weights)) and res.weights.sum() == pytest.approx(1.0)
    # A well-conditioned matrix with the same guard is untouched.
    assert not re.min_variance_portfolio(np.diag([1.0, 0.5]), max_condition=1e8).regularized


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.0, 2.0], [2.0, 1.0]]),  # indefinite (eigenvalue -1)
        np.array([[1.0, 0.2], [0.3, 1.0]]),  # asymmetric
        np.array([[1.0, np.nan], [np.nan, 1.0]]),
        np.zeros((2, 2)),
        np.ones((2, 3)),
    ],
)
def test_invalid_covariances_are_rejected(bad):
    with pytest.raises(ValueError):
        re.min_variance_portfolio(bad)


# ============================================================================ positions & margin
def test_position_tracker_average_cost_hand_example():
    pt = re.PositionTracker(tick_size=1.0)
    pt.on_fill(7, +10, 100.0)
    pt.on_fill(7, +10, 110.0)
    p = pt.position(7)
    assert (p.qty, p.avg_price) == (20, 105.0)
    pt.on_fill(7, -15, 120.0)  # realise 15 * (120 - 105) = 225
    assert (p.qty, p.avg_price, p.realized) == (5, 105.0, 225.0)
    assert p.unrealized(100.0) == pytest.approx(-25.0)
    pt.on_fill(7, -10, 90.0)  # close 5 @ 90 (-75), flip to -5 @ 90
    assert (p.qty, p.avg_price, p.realized) == (-5, 90.0, 150.0)
    pt.on_fill(7, +5, 80.0)  # close short: +50
    assert (p.qty, p.avg_price, p.realized) == (0, 0.0, 200.0)
    # Accounting identity: realised + unrealised == cash + qty * mark
    assert p.realized + p.unrealized(95.0) == pytest.approx(p.cash + p.qty * 95.0)


def test_position_tracker_consumes_engine_trade_tape():
    # columns: seq, maker, taker, price, qty, maker_client, taker_client, taker_side
    tape = np.array(
        [
            [1, 10, 20, 10_000, 5, 1, 2, 0],  # client 2 buys 5 from client 1 @ 100.00
            [2, 11, 21, 10_010, 3, 2, 1, 1],  # client 1 sells 3 to client 2 @ 100.10
        ],
        dtype=np.int64,
    )
    pt = re.PositionTracker(tick_size=0.01)
    pt.apply_trades(tape)
    assert pt.position(2).qty == 8 and pt.position(1).qty == -8
    assert pt.net_position() == 0
    assert sum(pt.mark_to_market(10_005).values()) == pytest.approx(0.0, abs=1e-12)


def test_margin_call_matches_textbook_gold_example():
    # Hull: 2 gold futures, initial $6,000 and maintenance $4,500 per contract.
    m = re.MarginEngine(initial_per_contract=6_000, maintenance_per_contract=4_500, deposit=12_000)
    assert m.check(0, position=2, pnl=-2_999.99) is None  # equity 9,000.01 >= 9,000
    assert m.check(1, position=2, pnl=-3_000.00) is None  # exactly at maintenance: no call
    alert = m.check(2, position=2, pnl=-3_060.0)  # equity 8,940 < 9,000
    assert alert is not None
    assert alert.equity == pytest.approx(8_940.0)
    assert alert.maintenance_requirement == pytest.approx(9_000.0)
    assert alert.call_amount == pytest.approx(3_060.0)  # restore to initial 12,000
    assert m.deposits == pytest.approx(15_060.0)  # call met
    assert m.check(3, position=2, pnl=-3_060.0) is None  # back at initial margin
    assert m.check(4, position=0, pnl=-1e9) is None  # flat: no requirement
    with pytest.raises(ValueError):
        re.MarginEngine(100, 120, 0)


# ============================================================================ integration
@pytest.fixture(scope="module")
def replay_run():
    return replay.run_replay(replay.MarketConfig(steps=600, seed=3), depth=5)


def test_replay_through_cpp_engine_is_internally_consistent(replay_run):
    r = replay_run
    assert r.final_invariants[0], r.final_invariants[1]
    assert r.stats["trades"] > 1_000 and r.stats["stp_events"] > 0
    both = (r.best_bid >= 0) & (r.best_ask >= 0)
    assert np.all(r.best_bid[both] < r.best_ask[both]), "book crossed"
    # Per-command filled quantities must equal the trade tape (taker side of every fill).
    assert r.results[:, 1].sum() == r.trades[:, 4].sum()
    assert r.results[:, 4].sum() == r.trades.shape[0]
    # Trade sequence numbers are gap-free and every trade is at a positive price.
    assert np.array_equal(r.trades[:, 0], np.arange(1, r.trades.shape[0] + 1))
    assert np.all(r.trades[:, 3] > 0)
    # L2 levels are strictly ordered (bids descending, asks ascending).
    for t in range(0, r.config.steps, 50):
        b = r.l2_bids[t][r.l2_bids[t][:, 2] > 0, 0]
        a = r.l2_asks[t][r.l2_asks[t][:, 2] > 0, 0]
        assert np.all(np.diff(b) < 0) and np.all(np.diff(a) > 0)


def test_replay_is_deterministic():
    a = replay.run_replay(replay.MarketConfig(steps=150, seed=99))
    b = replay.run_replay(replay.MarketConfig(steps=150, seed=99))
    assert np.array_equal(a.trades, b.trades) and np.array_equal(a.commands, b.commands)


def test_end_to_end_replay_cpp_engine_risk_engine(replay_run):
    rep = re.run_risk_on_replay(replay_run, client=1, hedge_window=40)
    # Every trade has a buyer and a seller: positions and MTM PnL are zero-sum at every step.
    assert np.all(rep.net_position_all_clients == 0)
    assert np.allclose(rep.total_pnl_all_clients, 0.0, atol=1e-6)
    # Average-cost accounting identity holds for every client at the final mark.
    mark = rep.marks[-1]
    for pos in rep.tracker.positions.values():
        assert pos.total_pnl(mark) == pytest.approx(pos.cash + pos.qty * mark, abs=1e-6)
    assert rep.pnl.shape == (replay_run.config.steps,)
    assert rep.hedge is not None and 0.0 <= rep.hedge.effectiveness <= 1.0
    assert np.isfinite(rep.hedge.hedge_ratio)
    finite = np.isfinite(rep.rolling_r2)
    assert finite.any() and np.all((rep.rolling_r2[finite] >= 0) & (rep.rolling_r2[finite] <= 1))
    assert rep.portfolio is not None and rep.portfolio.weights.sum() == pytest.approx(1.0)
    for alert in rep.margin_alerts:
        assert alert.equity < alert.maintenance_requirement
        assert alert.call_amount == pytest.approx(alert.initial_requirement - alert.equity)
