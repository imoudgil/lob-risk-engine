# lob-risk-engine

A **zero-allocation C++20 limit order book** with a lock-free dual-thread matching pipeline, plus a
**Python quant replay & risk lab** driven through pybind11.

Every claim below is enforced by a test, and every number was measured on the machine listed. The
numbers come from real runs and were copied in unchanged.

| | Result (Apple M4, Apple clang 17, `-O3 -DNDEBUG`) |
|---|---|
| Single-thread matching throughput | **26.5 – 28.2 M msgs/s** (10 M-message run, two runs) |
| Per-operation latency, `OrderBook::execute` | **p50 42 ns · p99 166 ns · p99.9 209 ns**, at the 42 ns timer resolution |
| Dual-thread SPSC pipeline throughput | **21.0 – 21.2 M msgs/s** end to end (submit → match → report) |
| Pipeline round trip (window 1) | **p50 208 ns · p99 333 ns** |
| Heap allocations on the hot path | **0**: asserted across 10,000 mixed book ops and 20,000 pipeline commands |
| Differential fuzz vs. reference oracle | **250,000** commands (+140,000 in 3 extra configs): identical trades and top-10 L2 |
| SPSC / pipeline stress | **5,000,000** messages ×3 scenarios: 0 dropped, 0 reordered, 0 torn |
| C++ tests | **71/71** Debug+ASan+UBSan · **70/70** Release (Clang 17, GCC 14.4, GCC 16.2) · **70/70** TSan |
| Python tests | **34/34** `pytest` (closed-form quant checks + C++ integration) |

---

## Architecture

```
                         ┌──────────────────────────── Python quant lab ─────────────────────────────┐
                         │ replay.py  OU latent value · Hawkes arrivals · liquidity shocks · sweeps  │
                         │      │ (N,7) int64 command matrix per step         ▲ results / trade tape │
                         │      ▼                                             │ L2 snapshots         │
                         │ lob_engine (pybind11): GIL released, per-book mutex, range-checked fields │
                         │ risk_engine.py MTM PnL · h* & R² · min-variance · F0=S·e^{(r-q)T} · margin│
                         └────────────────────────────────────┬──────────────────────────────────────┘
                                                              │
   ┌────────────── gateway thread ───────────────┐            │           ┌──────────── matching thread ─────────────┐
   │ try_submit(OrderCommand)                    │  SPSC ring │           │ pop batch(64) → OrderBook::execute()     │
   │   ─────────────────────────────────────────►│═══════════►│══════════►│                                          │
   │ try_poll(ExecEvent)                         │  SPSC ring │           │ Trade events + 1 terminal report / cmd   │
   │   ◄─────────────────────────────────────────│◄═══════════│◄══════════│ (back-pressure: never drops)             │
   └─────────────────────────────────────────────┘            │           └──────────────────────────────────────────┘
          producer head ║ consumer tail: separate 128 B lines, acquire/release only, cached peer indices
                                                              │
   ┌──────────────────────────────────────── OrderBook (no heap after construction) ──────────────────────────────────┐
   │  OrderIndex: open addressing, keyed splitmix64, load ≤ 0.5, backward-shift delete       id → OrderNode*          │
   │  LevelLadder ×2: contiguous prices[] + levels[] sorted worst→best (best at back)       O(1) top of book          │
   │  PriceLevel ─► OrderNode ⇄ OrderNode ⇄ OrderNode   intrusive FIFO, 64 B nodes          O(1) cancel / modify-down │
   │  MemoryPool<OrderNode>, MemoryPool<PriceLevel>: slab + intrusive free list, ASan-poisoned free slots             │
   └──────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

```
cpp/include/lob/   types.hpp · platform.hpp · memory_pool.hpp · ring_buffer.hpp · order_book.hpp · engine_pipeline.hpp
cpp/src/           order_book.cpp · engine_pipeline.cpp · bindings.cpp (pybind11)
cpp/tests/         test_alloc_guard · test_book_invariants · test_differential_fuzz · test_spsc_stress · test_adversarial
cpp/bench/         bench_throughput.cpp
cpp/testing/       deterministic RNG, workload generator (shadow book), cycle clock, gtest harness
python/            replay.py · risk_engine.py · tests/
.github/           copilot-instructions.md (engineering guardrails) · workflows/ci.yml
```

## Matching semantics

| Feature | Behaviour |
|---|---|
| Priority | Price, then time (FIFO per level). Trades execute at the **resting** price, so the taker gets any price improvement. |
| `Limit` | Matches what crosses; the remainder rests. |
| `Market` | Matches at any price (the price field is ignored); the remainder is cancelled. |
| `IOC` | Matches what crosses at the limit; the remainder is cancelled. |
| `FOK` | Read-only liquidity pre-scan in exact matching order, including STP stops. Either the full quantity fills or nothing changes. |
| Self-trade prevention | Cancel-newest. If the next maker has the taker's non-zero `ClientId`, the incoming remainder is cancelled, the maker is untouched, and earlier fills stand. `ClientId 0` is exempt; STP can be turned off in config. |
| `cancel_order` | O(1) unlink through the id index. An emptied level is removed from the ladder; this costs O(k) in the number of better levels. |
| `modify_order` | Same price with qty ≤ leaves: reduced in place and keeps priority. Price change or qty increase: the order is pulled and re-entered as a new Limit, loses priority and may trade. Everything is validated first, so a rejected modify never cancels the original. |
| Validation | Side → type → `qty > 0` → `price > 0` (except Market) → duplicate live id → capacity → level-qty overflow. |
| Capacity | Checked before any mutation and reported as `RejectReason::PoolExhausted`. Nothing throws on the hot path. |
| Overflow safety | `price × qty` is never formed. Additions are checked in subtraction form (`a > MAX − b`). `mid = bid + (ask − bid)/2`. |
| Sinks | Trades are pushed to a caller-supplied `TradeSink` (fixed `TradeBuffer`, callback, or the pipeline's ring). The book is fully consistent when the sink runs. A re-entrant mutation returns `ReentrantCall`. |

## Hot-path zero-allocation guarantee

The following perform **no** `new`, `delete`, `malloc`, container growth, `std::string` or throw:
`add_order`, `cancel_order`, `modify_order`, `execute`, the internal `match`, and the pipeline's
matching loop.

* **How:** all storage is sized and pre-faulted in constructors: the order and level slabs, the
  2×-capacity id hash table, the per-side price ladders and the ring buffers. Running out of space
  returns a reject.
* **Proof:** `test_alloc_guard.cpp` replaces every global `operator new`/`delete` overload with
  counting versions. It warms the book up, arms the guard, and runs 10,000 mixed operations
  (Limit / Market / IOC / FOK fills and kills / cancel / modify / STP / rejects), asserting
  `allocs == 0 && frees == 0`. A second test arms a process-wide guard while 20,000 commands flow
  through the live two-thread pipeline. A self-test first checks that the hook really sees
  allocations, so the zero cannot be vacuous.
* **Memory safety:** under ASan, free pool slots are poisoned, so a use-after-free or double free of
  a pooled order is reported like a heap bug. A death test demonstrates this.

## Lock-free pipeline

* `SPSCRingBuffer<T>` has power-of-two capacity and monotonically increasing `size_t` indices.
  Wrap-around at `SIZE_MAX` is tested.
* The producer writes the slot and then does `head.store(release)`. The consumer does
  `head.load(acquire)`, reads the slot, then `tail.store(release)`. Each side keeps a private cached
  copy of the peer's index and only reloads it when the ring looks full or empty. No `seq_cst`
  anywhere.
* Producer state, consumer state and the immutable fields each sit on their own
  **128-byte-aligned** line (`alignas(kFalseSharingRange)`, which is at least `alignas(64)`). 128
  bytes covers Apple M-series lines and Intel's adjacent-line prefetcher.
* `EnginePipeline` emits zero or more `Trade` events followed by exactly one terminal report per
  command, in order. `stop()` is for setups with a dedicated consumer thread. `stop_and_drain(fn)`
  is for a gateway thread that is both producer and consumer (see audit finding 1).

## Verification

| Suite | Tests | What it proves |
|---|---:|---|
| `test_book_invariants` | 48 | FIFO; multi-level sweeps; partial fills; cancel head, middle and tail; modify-down keeps priority while qty-up and re-price lose it; IOC and Market remainders; FOK all-or-nothing (including when STP blocks it); STP cancel-newest; duplicate ids; non-positive price/qty; invalid enums; INT64 extremes; pool exhaustion; L2 clamping; deep ladders; pool, ring and index unit tests |
| `test_differential_fuzz` | 4 | Seeded random streams compared against an independent `std::map` + `std::list` oracle after **every** command, covering results, the full trade sequence (seq, price, qty, maker/taker ids and clients) and top-10 L2 on both sides. Configs: **250k** main, 60k with tiny pools, 50k with STP off, 30k with near-`INT64_MAX` prices and quantities |
| `test_spsc_stress` | 3 | 5M messages via the single-item API, 5M via random batches, and 5M commands through `EnginePipeline` (three threads). The pipeline's event-stream FNV digest and final book must match a single-threaded reference run |
| `test_alloc_guard` | 4 | Allocation self-test, 10k book ops, an exhaustion path and the two-thread pipeline: **0 allocations** |
| `test_adversarial` | 11 (+1 ASan death test) | Regression tests from the self-audit (below) |
| `pytest` | 34 | Closed-form quant checks, binding buffer, GIL and thread-safety tests, end-to-end replay → C++ → risk |

Fuzz coverage counters from the Release run (the test fails if any interesting path goes
unexercised):

```
[fuzz seed=12648430 ops=250000] trades=82654 stp=12893 fok(kill/fill)=8892/3939 modify(keep/requeue/cross)=14974/16454/376 pool_exhausted=0 qty_overflow=0
[fuzz seed=195936478 ops=60000] trades=9018 stp=1514 fok(kill/fill)=2724/435 modify(keep/requeue/cross)=790/676/0 pool_exhausted=17614 qty_overflow=0
[fuzz seed=388821 ops=50000] trades=20841 stp=0 fok(kill/fill)=1574/998 modify(keep/requeue/cross)=2147/2384/47 pool_exhausted=0 qty_overflow=0
[fuzz seed=4277009102 ops=30000] trades=8575 stp=1392 fok(kill/fill)=1045/474 modify(keep/requeue/cross)=797/891/21 pool_exhausted=0 qty_overflow=3928
[alloc-guard] limit=4980 market=308 ioc=812 fok(kill/fill)=251/148 cancel=2496 modify=964 trades=2581 stp=331 rejects=41 allocs=0
[pipeline-stress] commands=5000000 trades=1643894 digest=40d21bc157c6f396
```

Build matrix run locally on macOS 15.6 / Apple M4:

| Configuration | Result | Wall time |
|---|---|---:|
| Debug + `-fsanitize=address,undefined -fno-sanitize-recover=all` (Apple clang 17) | 71/71 passed | 14.5 s |
| Release `-O3 -DNDEBUG` (Apple clang 17) | 70/70 passed | 0.7 s |
| Release `-Werror` (GCC 16.2, libstdc++) | 70/70 passed | 1.4 s |
| Release and Debug `-Werror` (GCC 14.4, the CI compiler) | 70/70 + 70/70 passed | — |
| `-fsanitize=thread` RelWithDebInfo (Apple clang 17) | 70/70 passed, 0 race reports | 27.3 s |
| x86-64 build under Rosetta 2 (exercises the `rdtsc` clock path) | fuzz 4/4 passed | — |
| `pytest -v` (Python 3.12, NumPy 2.5.5, pybind11 3.1) | 34/34 passed | 0.6 s |

## Benchmarks

Command: `./build/release/bench_throughput` (10,000,000 measured messages after a 1,000,000-message
warm-up). The workload generator drives a *shadow* order book, so cancels and modifies target
orders that are genuinely live. Only the intentional 1% of bad ids are rejected (0.35% of messages),
so cheap rejects do not inflate throughput. The official run, copied unchanged:

| Environment | |
|---|---|
| CPU | Apple M4 (10 hardware threads) |
| Compiler | Apple LLVM 17.0.0 (clang-1700.0.13.5) |
| Build | Release `-O3 -DNDEBUG` |
| Timer | `cntvct_el0`, 1.00 ns/tick, **~42 ns resolution**, 8.9 ns mean read-pair overhead (included in latencies) |
| Workload | 10,000,000 msgs after 1,000,000 warm-up: 50.0% limit, 15.0% IOC/FOK/market, 25.0% cancel, 10.0% modify |

### Throughput

| Scenario | Messages | Trades | Wall time (s) | Throughput (msgs/s) | ns/msg |
|---|---:|---:|---:|---:|---:|
| Single-thread `OrderBook::execute` | 10,000,000 | 3,289,626 | 0.355 | 28,164,439 | 35.5 |
| Dual-thread SPSC pipeline (in-flight window 4096) | 10,000,000 | 3,289,626 | 0.473 | 21,155,136 | 47.3 |
| Dual-thread SPSC pipeline (in-flight window 64) | 10,000,000 | 3,289,626 | 0.474 | 21,105,783 | 47.4 |
| Dual-thread SPSC pipeline (in-flight window 1) | 10,000,000 | 3,289,626 | 2.268 | 4,409,045 | 226.8 |

### Latency (nanoseconds)

| Scenario | p50 | p95 | p99 | p99.9 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
| `OrderBook::execute` (single thread, per op) | 42 | 125 | 166 | 209 | 30560 | 62 |
| Pipeline submit->report, in-flight window 4096 | 191898 | 207605 | 236224 | 418704 | 706779 | 193548 |
| Pipeline submit->report, in-flight window 64 | 2917 | 3600 | 4500 | 15083 | 93344 | 3012 |
| Pipeline submit->report, in-flight window 1 (round trip) | 208 | 292 | 334 | 625 | 2198266 | 214 |

End state: 2005 resting orders across 62 price levels; 34726 rejects in the measured window
(intentional unknown-id cancels/modifies).

A second run of the same binary gave 26,478,732 msgs/s single-thread, 21,047,017 / 21,100,476
msgs/s for the pipeline at windows 4096 / 64, and 4,556,490 msgs/s at window 1. Per-op latency
percentiles were identical (42 / 125 / 166 / 209 ns) and the round trip was p50 208 ns, p99 333 ns.

**How to read these numbers**

* The Apple M4 exposes its 24 MHz generic timer scaled to 1 GHz, so per-operation times are
  quantised to about 41.7 ns. A p50 of 42 ns means one timer tick or less. The 35.5 ns/msg
  throughput figure, measured over a whole wall-clock interval, is the precise mean cost. On x86
  the bench uses a calibrated `rdtsc` instead.
* Pipeline latency at large windows follows Little's law: about 4096 in-flight messages × 47 ns
  ≈ 192 µs of queueing. Window 1 isolates the pure cross-core handoff (about 208 ns round trip,
  i.e. two one-way SPSC transfers plus matching).
* `max` values are single OS preemptions on a laptop with no core isolation. macOS has no hard CPU
  affinity, so the matching thread asks for `QOS_CLASS_USER_INTERACTIVE`. On Linux, pin it with
  `taskset`.

## Python quant replay & risk lab

`python/replay.py` generates order flow with these components and sends each step to C++ as one
batch:

* an Ornstein–Uhlenbeck latent value, $dX = \kappa(\mu - X)\,dt + \sigma\,dW$, in ticks
* Hawkes-style clustered arrivals, $\lambda_t = \lambda_0 + \sum \alpha\,\beta^{t-s}$ per trade
* informed taker flow leaning toward the latent value
* liquidity shocks that pull 50–90% of one side
* multi-level IOC and Market sweeps

It exports L2 depth, top of book and the trade tape. Real output:

```
$ python python/replay.py --steps 2000 --seed 7
{ "steps": 2000, "commands": 102751, "trades": 33951, "volume": 713216,
  "reject_rate": 0.0036690640480384618, "stp_events": 2975, "mean_spread_ticks": 1.382,
  "mid_first": 9999.0, "mid_last": 10000.0, "resting_orders": 973, "invariants_ok": true }
```

`python/risk_engine.py`:

| Component | Formula / rule |
|---|---|
| `PositionTracker` | Average-cost position, cash, realised and unrealised PnL per client, built from the C++ trade tape. Identity: realised + unrealised = cash + q·mark. |
| `optimal_hedge_ratio`, `rolling_hedge_ratio` | $h^* = \rho\,\sigma_S/\sigma_F$, effectiveness $R^2 = \rho^2$, $N^* = h^* Q_A/Q_F$ |
| `min_variance_portfolio` | $w = \dfrac{\Sigma^{-1}\mathbf 1}{\mathbf 1^\top\Sigma^{-1}\mathbf 1}$ via `np.linalg.solve`. The covariance must be finite, symmetric and PSD. If $\kappa(\Sigma)$ exceeds the limit, a ridge $\lambda I$ is added with $\lambda = (\lambda_{max} - c\,\lambda_{min})/(c-1)$. Returns variance and Sharpe. |
| `futures_fair_value`, `BasisMonitor` | $F_0 = S_0 e^{(r-q)T}$; basis $S-F$; mispricing alerts in bps |
| `MarginEngine` | Margin call when equity < maintenance; the call restores equity to the initial requirement |

The tests check each formula against hand-derived closed forms with `pytest.approx` or
`np.allclose`:

* $h^* = 10/11$ and $R^2 = 5/11$ on a 4-point sample
* the two-asset weights $(0.75, 0.25)$ with $\sigma_p^2 = 0.03375$
* Hull's 37.14-contract hedge and USD 3,060 gold margin call
* singular and ill-conditioned covariances

The end-to-end test runs `replay.py` through the compiled engine into the risk engine. It asserts
that positions and MTM PnL are **zero-sum across all clients at every step** (observed max |ΣPnL| =
5.7e-9), that Σ per-command fills equals Σ trade-tape quantity, that the book is never crossed, and
that trade sequence numbers have no gaps.

## Build & test

Requirements: CMake ≥ 3.25 and a C++20 compiler. Verified with Apple clang 17, GCC 14.4 and GCC 16.2
locally, and Clang 18 / GCC 14 in CI. The lab needs Python ≥ 3.9. Ninja is optional.

```bash
# Debug + ASan/UBSan
cmake -S . -B build/debug-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DLOB_SANITIZE=address,undefined
cmake --build build/debug-asan && ctest --test-dir build/debug-asan --output-on-failure -j

# Release: tests + 10M-message benchmark
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release && ctest --test-dir build/release -j
./build/release/bench_throughput            # LOB_BENCH_MESSAGES=1000000 for a quick run

# ThreadSanitizer
cmake -S . -B build/tsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLOB_SANITIZE=thread -DLOB_BUILD_BENCH=OFF
cmake --build build/tsan && ctest --test-dir build/tsan -j

# Python: compiles lob_engine into the venv via scikit-build-core, then runs pytest
python3 -m venv .venv && .venv/bin/pip install ".[test]" && .venv/bin/python -m pytest -v
```

Options: `LOB_BUILD_TESTS`, `LOB_BUILD_BENCH`, `LOB_BUILD_PYTHON` (dev build of the module into
`build/*/python`), `LOB_NATIVE` (`-march`/`-mcpu=native`), and `LOB_SANITIZE`.
`LOB_STRESS_MESSAGES` shortens the stress tests.

**CI** (`.github/workflows/ci.yml`, Ubuntu 24.04 + macOS 14):

* GCC 14 and Clang 18 `-Werror` builds in Debug with ASan and UBSan
* a GCC 14 Release run of the 250k differential fuzz, the full suite and a 1M benchmark smoke run
  (published to the job summary)
* Clang 18 TSan on the SPSC, pipeline, adversarial and alloc-guard suites
* `pytest` on Linux and macOS

## Adversarial self-audit

I reviewed the code for false sharing, memory-ordering bugs, FOK partial-fill leaks, priority bugs
in `modify`, integer overflows, pool-exhaustion handling and Python GIL/buffer issues. Each finding
below was fixed and given a regression test, and every configuration was then re-run to 100%
green.

| # | Finding | Fix | Regression test |
|---|---|---|---|
| 1 | **Deadlock.** `stop()` joined the matching thread while the caller was the only consumer. With a full outbound ring, the matching thread waited for space while the caller waited in `join()`. | `stop_and_drain(fn)` plus a release/acquire `finished_` flag | `StopAndDrainCannotDeadlockWhenCallerIsSoleConsumer` (watchdog); `DestroyingARunningPipelineWithFullOutboundDoesNotHang` |
| 2 | **Hash flooding.** OrderIds are client-controlled and the index hash was unkeyed, so colliding ids could be precomputed. | Per-book keyed hash (`BookConfig::hash_seed`, random by default) | `HashFloodingClusterWithWrapAroundStaysExact`; `OrderBookWithCollidingIdsKeepsInvariants` |
| 3 | `size_approx()` could exceed capacity for a third-thread observer. | Clamped to capacity | `SpscIndicesWrapAroundSizeMax` (two threads plus an observer across the `SIZE_MAX` wrap) |
| 4 | `MemoryPool::owns()` compared unrelated pointers with `<`, which is unspecified behaviour. | Integer address arithmetic | `MemoryPoolOwnsRejectsInteriorAndForeignPointers` |
| 5 | The bindings reserved 2N trade-tape entries for any batch size. | Reservation capped at 2^20 entries | `test_trade_tape_grows_past_bounded_reservation` (about 1.1M trades from one batch) |
| — | Guarantees locked in against future refactors | — | FOK blocked by STP on a deeper level never partially fills · a rejected modify keeps the order and its queue slot · sinks see a consistent book and cannot re-enter · modify into a self-trade is STP-cancelled · extreme ids and garbage Market prices · ASan catches a pool double free |

The GCC pass also caught three portability warnings that Clang had accepted: a dangling `else`
inside gtest macros, a redundant `std::move`, and an intentional `malloc`/`free` pairing in the
allocation guard that GCC inlined and flagged. All were fixed.

## Known trade-offs

* **Deep-book inserts.** Inserting a price far from the touch costs an O(L) memmove of the ladder
  (L ≤ `max_levels`). Flow near the top of book is O(1)-ish. Use price bands or a smaller
  `max_levels` to bound worst-case latency.
* **Conservative capacity check.** When the order or level pool is full, a marketable Limit is
  rejected up front even if it would have filled completely. This keeps the book from ever being
  left half-processed.
* **Integer mid-price.** `mid_price()` returns the floor in ticks. The Python lab uses
  `(bid + ask) / 2`.
* **Python batch ids.** Batch ingestion uses int64 matrices, so order ids must be < 2^63 there.
  The single-order API accepts the full `uint64` range.
