"""Synthetic market-microstructure order flow replayed through the C++ ``lob_engine``.

The generator produces realistic, *batched* order flow:

* **Mean-reverting latent value** - an Ornstein-Uhlenbeck process (in ticks) that informed
  traders lean towards, so the traded mid inherits mean reversion.
* **Clustered arrivals** - order counts per step are Poisson with a self-exciting (Hawkes-style)
  intensity that jumps with trade activity and decays geometrically.
* **Liquidity shocks** - occasional events in which most resting orders on one side are pulled.
* **Sweeps** - occasional large aggressive orders that walk several price levels.

Every step is sent to C++ as one ``(N, 7)`` int64 command matrix via
``OrderBook.process_batch`` (no per-order Python->C++ call overhead). L2 depth, top-of-book and
the trade tape are exported as NumPy arrays.

Run ``python python/replay.py --steps 2000 --seed 7 --out telemetry.npz`` for a CLI summary.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

import lob_engine

CMD_ADD, CMD_CANCEL, CMD_MODIFY = 0, 1, 2
BUY, SELL = 0, 1
LIMIT, MARKET, IOC, FOK = 0, 1, 2, 3

# Column indices of the trade tape returned by lob_engine (see lob_engine.TRADE_COLUMNS) plus
# the replay step appended by this module.
T_SEQ, T_MAKER, T_TAKER, T_PRICE, T_QTY, T_MAKER_CL, T_TAKER_CL, T_SIDE, T_ROW, T_STEP = range(10)


@dataclass(frozen=True)
class MarketConfig:
    steps: int = 2_000
    seed: int = 7
    tick_size: float = 0.01
    start_mid_ticks: int = 10_000  # $100.00 at a one-cent tick
    kappa: float = 0.05  # OU mean-reversion speed per step
    sigma_ticks: float = 1.2  # OU diffusion, ticks per sqrt(step)
    base_intensity: float = 18.0  # baseline expected orders per step
    hawkes_alpha: float = 0.35  # intensity jump per trade in the previous step
    hawkes_decay: float = 0.80  # geometric decay of the excitation per step
    max_intensity: float = 250.0
    shock_prob: float = 0.01  # probability of a liquidity shock per step
    sweep_prob: float = 0.03  # probability of an aggressive multi-level sweep per step
    n_clients: int = 8  # client ids 1..n trade; 0 is used for anonymous liquidity
    max_depth_ticks: int = 25
    book_max_orders: int = 1 << 18
    book_max_levels: int = 1 << 14


@dataclass
class ReplayResult:
    config: MarketConfig
    commands: np.ndarray  # (N, 7) int64, every command sent
    results: np.ndarray  # (N, 6) int64, per-command engine results
    trades: np.ndarray  # (M, 10) int64, trade tape incl. replay step
    best_bid: np.ndarray  # (steps,) int64 ticks, -1 when empty
    best_ask: np.ndarray  # (steps,) int64 ticks, -1 when empty
    mid_ticks: np.ndarray  # (steps,) float, NaN when one side is empty
    fair_ticks: np.ndarray  # (steps,) latent OU value
    l2_bids: np.ndarray  # (steps, depth, 3) [price, qty, count], zero padded
    l2_asks: np.ndarray
    step_of_command: np.ndarray  # (N,) replay step of each command
    final_invariants: tuple = ("", "")
    stats: Dict[str, float] = field(default_factory=dict)

    @property
    def spread_ticks(self) -> np.ndarray:
        both = (self.best_bid >= 0) & (self.best_ask >= 0)
        return np.where(both, self.best_ask - self.best_bid, -1)

    def to_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            commands=self.commands,
            results=self.results,
            trades=self.trades,
            best_bid=self.best_bid,
            best_ask=self.best_ask,
            mid_ticks=self.mid_ticks,
            fair_ticks=self.fair_ticks,
            l2_bids=self.l2_bids,
            l2_asks=self.l2_asks,
        )


class OrderFlowGenerator:
    """Stateful generator that emits one command batch per step and learns from engine feedback."""

    def __init__(self, cfg: MarketConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.fair = float(cfg.start_mid_ticks)
        self.excitation = 0.0
        self.next_id = 1
        # live resting orders we know about: id -> [side, price, remaining qty]
        self.live: Dict[int, List[int]] = {}

    # ------------------------------------------------------------------ latent value
    def _advance_fair(self) -> None:
        c = self.cfg
        self.fair += c.kappa * (c.start_mid_ticks - self.fair) + c.sigma_ticks * self.rng.standard_normal()

    def _new_ids(self, n: int) -> np.ndarray:
        ids = np.arange(self.next_id, self.next_id + n, dtype=np.int64)
        self.next_id += n
        return ids

    # ------------------------------------------------------------------ one batch
    def step(self, book_mid: Optional[float]) -> np.ndarray:
        c, rng = self.cfg, self.rng
        self._advance_fair()
        anchor = self.fair if book_mid is None else 0.5 * (self.fair + book_mid)
        intensity = min(c.base_intensity + self.excitation, c.max_intensity)
        n = int(rng.poisson(intensity))
        rows: List[np.ndarray] = []

        if n > 0:
            kind = rng.choice(6, size=n, p=[0.52, 0.22, 0.06, 0.09, 0.06, 0.05])
            # informed flow: lean aggressive orders towards the latent value
            edge = 0.0 if book_mid is None else np.clip((self.fair - book_mid) / 4.0, -0.35, 0.35)
            clients = rng.integers(0, c.n_clients + 1, size=n)

            # 0: passive limit orders around the anchor (geometric depth profile)
            m = int(np.sum(kind == 0))
            if m:
                side = rng.integers(0, 2, size=m)
                depth = np.minimum(rng.geometric(0.28, size=m), c.max_depth_ticks)
                base = np.rint(anchor).astype(np.int64)
                price = np.where(side == BUY, base - depth, base + depth)
                qty = rng.integers(1, 60, size=m) * np.where(rng.random(m) < 0.1, 5, 1)
                rows.append(self._adds(side, LIMIT, price, qty, clients[kind == 0]))
            # 1: cancels of known live orders
            m = int(np.sum(kind == 1))
            if m and self.live:
                ids = self._sample_live(m)
                rows.append(self._simple(CMD_CANCEL, ids))
            # 2: modifies (size-down keeps priority, reprice loses it)
            m = int(np.sum(kind == 2))
            if m and self.live:
                rows.append(self._modifies(self._sample_live(m), anchor))
            # 3..5: aggressive IOC / market / FOK leaning with the informed edge
            for k, otype in ((3, IOC), (4, MARKET), (5, FOK)):
                m = int(np.sum(kind == k))
                if not m:
                    continue
                side = np.where(rng.random(m) < 0.5 + edge, BUY, SELL)
                through = rng.integers(0, 4, size=m)
                base = np.rint(anchor).astype(np.int64)
                price = np.where(side == BUY, base + through, base - through)
                if otype == MARKET:
                    price = np.zeros(m, dtype=np.int64)
                qty = rng.integers(1, 80, size=m)
                rows.append(self._adds(side, otype, price, qty, clients[kind == k]))

        # liquidity shock: pull most of one side of the book
        if self.live and rng.random() < c.shock_prob:
            shock_side = int(rng.integers(0, 2))
            ids = np.array([i for i, v in self.live.items() if v[0] == shock_side], dtype=np.int64)
            if ids.size:
                pulled = rng.choice(ids, size=max(1, int(ids.size * rng.uniform(0.5, 0.9))), replace=False)
                rows.append(self._simple(CMD_CANCEL, pulled))
        # sweep: one large aggressive order walking several levels, leaning with the latent value
        if rng.random() < c.sweep_prob:
            lean = 0.0 if book_mid is None else 0.2 * float(np.sign(self.fair - book_mid))
            side = np.array([BUY if rng.random() < 0.5 + lean else SELL])
            qty = np.array([int(rng.integers(300, 1500))])
            otype = IOC if rng.random() < 0.5 else MARKET
            base = int(np.rint(anchor))
            limit = base + 15 if side[0] == BUY else base - 15
            price = np.array([limit if otype == IOC else 0], dtype=np.int64)
            rows.append(self._adds(side, otype, price, qty, np.zeros(1, dtype=np.int64)))

        if not rows:
            return np.empty((0, 7), dtype=np.int64)
        batch = np.concatenate(rows, axis=0)
        return batch[rng.permutation(batch.shape[0])]

    def _sample_live(self, m: int) -> np.ndarray:
        keys = np.fromiter(self.live.keys(), dtype=np.int64, count=len(self.live))
        return self.rng.choice(keys, size=min(m, keys.size), replace=False)

    def _adds(self, side, otype: int, price, qty, clients) -> np.ndarray:
        m = len(side)
        out = np.empty((m, 7), dtype=np.int64)
        out[:, 0] = CMD_ADD
        out[:, 1] = self._new_ids(m)
        out[:, 2] = side
        out[:, 3] = otype
        out[:, 4] = price
        out[:, 5] = qty
        out[:, 6] = clients
        return out

    @staticmethod
    def _simple(cmd: int, ids: np.ndarray) -> np.ndarray:
        out = np.zeros((ids.size, 7), dtype=np.int64)
        out[:, 0] = cmd
        out[:, 1] = ids
        return out

    def _modifies(self, ids: np.ndarray, anchor: float) -> np.ndarray:
        out = np.zeros((ids.size, 7), dtype=np.int64)
        out[:, 0] = CMD_MODIFY
        out[:, 1] = ids
        for r, oid in enumerate(ids):
            side, price, qty = self.live[int(oid)]
            if self.rng.random() < 0.6:  # size down at the same price
                out[r, 4], out[r, 5] = price, max(1, qty // 2)
            else:  # reprice nearer the anchor
                depth = int(self.rng.integers(1, 6))
                base = int(np.rint(anchor))
                out[r, 4] = base - depth if side == BUY else base + depth
                out[r, 5] = int(self.rng.integers(1, 60))
        return out

    # ------------------------------------------------------------------ engine feedback
    def observe(self, batch: np.ndarray, results: np.ndarray, trades: np.ndarray) -> None:
        """Apply engine feedback in exact execution order: row i's trades, then row i's result."""
        rows = trades[:, 8] if trades.size else np.empty(0, dtype=np.int64)
        bounds = np.searchsorted(rows, np.arange(batch.shape[0] + 1)).tolist()
        makers, fills = trades[:, 1].tolist(), trades[:, 4].tolist()
        for i, ((cmd, oid, side, _otype, price, _qty, _cl), res) in enumerate(
            zip(batch.tolist(), results.tolist())
        ):
            for j in range(bounds[i], bounds[i + 1]):
                v = self.live.get(makers[j])
                if v is not None:
                    v[2] -= fills[j]
                    if v[2] <= 0:
                        del self.live[makers[j]]
            if res[0] != 0:  # rejected: no state change
                continue
            resting = res[2]
            if cmd == CMD_CANCEL:
                self.live.pop(oid, None)
            elif cmd == CMD_MODIFY:
                prev = self.live.get(oid)
                if resting > 0:
                    self.live[oid] = [prev[0] if prev else side, price, resting]
                else:
                    self.live.pop(oid, None)
            elif resting > 0:
                self.live[oid] = [side, price, resting]
        self.excitation = self.cfg.hawkes_decay * self.excitation + self.cfg.hawkes_alpha * trades.shape[0]


def run_replay(cfg: MarketConfig = MarketConfig(), depth: int = 5) -> ReplayResult:
    """Replay ``cfg.steps`` batches through a fresh C++ book and collect telemetry."""
    book = lob_engine.OrderBook(cfg.book_max_orders, cfg.book_max_levels, True)
    gen = OrderFlowGenerator(cfg)
    steps = cfg.steps
    best_bid = np.full(steps, -1, dtype=np.int64)
    best_ask = np.full(steps, -1, dtype=np.int64)
    mid = np.full(steps, np.nan)
    fair = np.empty(steps)
    l2b = np.zeros((steps, depth, 3), dtype=np.int64)
    l2a = np.zeros((steps, depth, 3), dtype=np.int64)
    cmds, ress, trades, step_of = [], [], [], []

    book_mid: Optional[float] = None
    for t in range(steps):
        batch = gen.step(book_mid)
        res, tr = book.process_batch(batch)
        gen.observe(batch, res, tr)
        cmds.append(batch)
        ress.append(res)
        step_of.append(np.full(batch.shape[0], t, dtype=np.int64))
        trades.append(np.column_stack([tr, np.full(tr.shape[0], t, dtype=np.int64)]))
        fair[t] = gen.fair
        bids, asks = book.l2_snapshot(depth)
        l2b[t, : bids.shape[0]] = bids
        l2a[t, : asks.shape[0]] = asks
        bb, ba = book.best_bid(), book.best_ask()
        best_bid[t] = -1 if bb is None else bb
        best_ask[t] = -1 if ba is None else ba
        if bb is not None and ba is not None:
            mid[t] = 0.5 * (bb + ba)
            book_mid = mid[t]

    trades_arr = np.concatenate(trades, axis=0) if trades else np.empty((0, 10), dtype=np.int64)
    commands = np.concatenate(cmds, axis=0)
    results = np.concatenate(ress, axis=0)
    ok, what = book.check_invariants()
    result = ReplayResult(
        config=cfg,
        commands=commands,
        results=results,
        trades=trades_arr,
        best_bid=best_bid,
        best_ask=best_ask,
        mid_ticks=mid,
        fair_ticks=fair,
        l2_bids=l2b,
        l2_asks=l2a,
        step_of_command=np.concatenate(step_of),
        final_invariants=(ok, what),
    )
    valid = ~np.isnan(mid)
    spreads = result.spread_ticks[result.spread_ticks >= 0]
    result.stats = {
        "steps": steps,
        "commands": int(commands.shape[0]),
        "trades": int(trades_arr.shape[0]),
        "volume": int(trades_arr[:, T_QTY].sum()) if trades_arr.size else 0,
        "reject_rate": float(np.mean(results[:, 0] != 0)) if results.size else 0.0,
        "stp_events": int(results[:, 5].sum()) if results.size else 0,
        "mean_spread_ticks": float(spreads.mean()) if spreads.size else float("nan"),
        "mid_first": float(mid[valid][0]) if valid.any() else float("nan"),
        "mid_last": float(mid[valid][-1]) if valid.any() else float("nan"),
        "resting_orders": int(book.order_count),
        "invariants_ok": bool(ok),
    }
    return result


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--out", type=str, default="")
    a = p.parse_args(argv)
    res = run_replay(MarketConfig(steps=a.steps, seed=a.seed), depth=a.depth)
    if a.out:
        res.to_npz(a.out)
    print(json.dumps(res.stats, indent=2))
    return 0 if res.stats["invariants_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
