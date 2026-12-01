"""Tests for the pybind11 boundary of lob_engine: batch semantics, buffer handling, enum range
checks, GIL release and thread-safety."""

import threading

import numpy as np
import pytest

import lob_engine as le

ADD, CANCEL, MODIFY = 0, 1, 2
BUY, SELL = 0, 1
LIMIT, MARKET, IOC, FOK = 0, 1, 2, 3
R = le.RejectReason


def cmd(c, oid, side=0, otype=0, price=0, qty=0, client=0):
    return [c, oid, side, otype, price, qty, client]


def test_batch_matching_results_and_trade_tape():
    book = le.OrderBook()
    batch = np.array(
        [
            cmd(ADD, 1, SELL, LIMIT, 101, 5),
            cmd(ADD, 2, SELL, LIMIT, 102, 5),
            cmd(ADD, 3, BUY, LIMIT, 102, 8),  # sweeps 101 then 102, price improvement on 101
            cmd(CANCEL, 2),
            cmd(MODIFY, 99, 0, 0, 100, 1),  # unknown id
        ],
        dtype=np.int64,
    )
    res, trades = book.process_batch(batch)
    assert res.shape == (5, 6) and res.dtype == np.int64
    assert list(res[2]) == [0, 8, 0, 0, 2, 0]  # filled 8 across 2 trades
    assert list(res[3]) == [0, 0, 0, 2, 0, 0]  # cancel returns remaining 2 lots
    assert res[4, 0] == int(R.UnknownOrderId)
    assert trades.shape == (2, 9)
    # seq, maker, taker, price, qty, maker_client, taker_client, taker_side, batch_row
    assert list(trades[0]) == [1, 1, 3, 101, 5, 0, 0, BUY, 2]
    assert list(trades[1]) == [2, 2, 3, 102, 3, 0, 0, BUY, 2]
    assert book.order_count == 0
    assert book.check_invariants() == (True, "ok")


def test_single_order_api_and_market_data():
    book = le.OrderBook(max_orders=64, max_levels=16)
    assert book.best_bid() is None and book.spread() is None and book.mid_price() is None
    book.add_order(1, le.Side.Buy, 99, 10)
    book.add_order(2, le.Side.Sell, 103, 4, le.OrderType.Limit, client=5)
    assert (book.best_bid(), book.best_ask(), book.spread(), book.mid_price()) == (99, 103, 4, 101)
    r = book.add_order(3, le.Side.Buy, 0, 6, le.OrderType.Market, client=5)  # STP vs order 2
    assert r["accepted"] and r["stp_triggered"] and r["cancelled"] == 6 and r["trades"] == []
    r = book.modify_order(1, 103, 10)
    assert r["filled"] == 4 and r["resting"] == 6 and r["trades"][0][1:5] == (2, 1, 103, 4)
    bids, asks = book.l2_snapshot(5)
    assert bids.tolist() == [[103, 6, 1]] and asks.shape == (0, 3)
    assert book.get_order(1)["qty"] == 6 and book.get_order(2) is None
    assert book.cancel_order(1)["cancelled"] == 6


def test_batch_rejects_malformed_shapes():
    book = le.OrderBook()
    with pytest.raises(ValueError):
        book.process_batch(np.zeros((3, 6), dtype=np.int64))
    with pytest.raises(ValueError):
        book.process_batch(np.zeros(7, dtype=np.int64))
    res, trades = book.process_batch(np.zeros((0, 7), dtype=np.int64))
    assert res.shape == (0, 6) and trades.shape == (0, 9)


def test_out_of_range_fields_are_rejected_before_narrowing():
    book = le.OrderBook()
    batch = np.array(
        [
            cmd(ADD, 1, 256, LIMIT, 100, 1),  # would wrap to Buy if narrowed blindly
            cmd(ADD, 2, -1, LIMIT, 100, 1),
            cmd(ADD, 3, BUY, 260, 100, 1),  # would wrap to Limit
            cmd(ADD, 4, BUY, LIMIT, 100, 1, client=2**32),  # would wrap to anonymous client 0
            cmd(ADD, -5, BUY, LIMIT, 100, 1),
            cmd(7, 6),
            cmd(ADD, 7, BUY, LIMIT, -100, 1),
            cmd(ADD, 8, BUY, LIMIT, 100, 0),
        ],
        dtype=np.int64,
    )
    res, _ = book.process_batch(batch)
    assert res[:, 0].tolist() == [
        int(R.InvalidSide),
        int(R.InvalidSide),
        int(R.InvalidOrderType),
        int(R.InvalidCommand),
        int(R.InvalidCommand),
        int(R.InvalidCommand),
        int(R.InvalidPrice),
        int(R.InvalidQty),
    ]
    assert book.order_count == 0


def test_non_contiguous_and_non_int64_buffers_are_converted_safely():
    book = le.OrderBook()
    base = np.array([cmd(ADD, i + 1, BUY, LIMIT, 100 - i, 1) for i in range(6)], dtype=np.int64)
    fortran = np.asfortranarray(base)
    strided = np.repeat(base, 2, axis=0)[::2]  # non-contiguous view
    as_float = base.astype(np.float64)
    for i, arr in enumerate((fortran, strided, as_float)):
        b = le.OrderBook()
        res, _ = b.process_batch(arr)
        assert np.all(res[:, 0] == 0) and b.order_count == 6, i
    res, _ = book.process_batch(base)
    base[:] = 0  # mutating the caller's buffer afterwards must not affect the book
    assert book.order_count == 6 and book.best_bid() == 100


def test_pool_exhaustion_surfaces_as_reject_not_exception():
    book = le.OrderBook(max_orders=2, max_levels=8)
    res, _ = book.process_batch(
        np.array([cmd(ADD, i, BUY, LIMIT, 100 - i, 1) for i in range(1, 4)], dtype=np.int64)
    )
    assert res[:, 0].tolist() == [0, 0, int(R.PoolExhausted)]
    with pytest.raises(ValueError):
        le.OrderBook(max_orders=0)


def test_large_batches_on_separate_books_run_in_parallel_threads():
    # GIL is released during matching; separate books must be fully independent.
    rng = np.random.default_rng(1)
    n = 50_000
    batch = np.zeros((n, 7), dtype=np.int64)
    batch[:, 0] = ADD
    batch[:, 1] = np.arange(1, n + 1)
    batch[:, 2] = rng.integers(0, 2, n)
    batch[:, 3] = IOC * (rng.random(n) < 0.3)
    batch[:, 4] = np.where(batch[:, 2] == BUY, 1000 - rng.integers(-3, 20, n), 1000 + rng.integers(-3, 20, n))
    batch[:, 5] = rng.integers(1, 50, n)
    ref_res, ref_trades = le.OrderBook().process_batch(batch)
    out = [None] * 4

    def work(i):
        out[i] = le.OrderBook().process_batch(batch)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for res, trades in out:
        assert np.array_equal(res, ref_res) and np.array_equal(trades, ref_trades)


def test_concurrent_access_to_one_book_is_serialised():
    book = le.OrderBook(max_orders=1 << 16, max_levels=1 << 12)
    errors = []

    def writer(offset):
        try:
            for k in range(200):
                ids = offset + k * 50 + np.arange(50)
                b = np.zeros((50, 7), dtype=np.int64)
                b[:, 0], b[:, 1], b[:, 2] = ADD, ids, (k % 2)
                b[:, 4] = np.where(b[:, 2] == BUY, 900, 1100) + (ids % 7)
                b[:, 5] = 1
                book.process_batch(b)
        except Exception as e:  # pragma: no cover - surfaced below
            errors.append(e)

    def reader():
        for _ in range(2000):
            book.l2_snapshot(10)
            book.best_bid()

    ts = [threading.Thread(target=writer, args=(o,)) for o in (1, 1_000_000)] + [threading.Thread(target=reader)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors
    assert book.order_count == 2 * 200 * 50
    assert book.check_invariants() == (True, "ok")


def test_trade_tape_grows_past_bounded_reservation():
    # Audit finding: the binding used to reserve 2 * N tape entries up front (unbounded memory for
    # huge batches). Reservation is now capped at 2^20 entries; a batch producing more trades than
    # the cap must still return the complete, ordered tape.
    n = (1 << 20) + 50_000
    book = le.OrderBook(max_orders=1 << 21, max_levels=1 << 10)
    batch = np.zeros((n + 1, 7), dtype=np.int64)
    batch[:n, 0] = ADD
    batch[:n, 1] = np.arange(1, n + 1)
    batch[:n, 2] = SELL
    batch[:n, 4] = 100 + (np.arange(n) % 8)
    batch[:n, 5] = 1
    batch[n] = cmd(ADD, n + 1, BUY, MARKET, 0, n)  # sweeps every resting order
    res, trades = book.process_batch(batch)
    assert res[n, 1] == n and res[n, 4] == n
    assert trades.shape == (n, 9)
    assert np.array_equal(trades[:, 0], np.arange(1, n + 1))
    assert np.all(np.diff(trades[:, 3]) >= 0)  # walked the ask ladder upwards
    assert book.order_count == 0
