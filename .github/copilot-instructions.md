# Copilot instructions — `lob-risk-engine`

These rules are **non-negotiable engineering guardrails** for every change in this
repository (human or AI authored). A change that violates any of them must not be merged.

## 1. Language & compiler discipline

- C++20 strictly: `-std=c++20` with `CMAKE_CXX_EXTENSIONS OFF`.
- Every first-party target builds with
  `-Wall -Wextra -Werror -Wpedantic` (plus the extra set in `CMakeLists.txt`:
  `-Wshadow -Wconversion -Wsign-conversion -Wold-style-cast -Wnon-virtual-dtor ...`).
  Fix warnings; never silence them with pragmas or by dropping flags.
- Code must compile cleanly on **both** Clang (macOS / Linux) and GCC (Linux CI).

## 2. Hot path: zero dynamic allocation

The matching-engine hot path is `OrderBook::add_order`, `cancel_order`,
`modify_order`, `execute`, the private `match`, and the matching-thread loop of
`EnginePipeline`. On these paths it is **forbidden** to:

- call `new`, `delete`, `malloc`, `free`, `realloc`, or anything that may call them;
- use reallocating containers (`std::vector::push_back`, `std::map`, `std::unordered_map`,
  `std::deque`, `std::list`, `std::function` with captures, ...);
- construct `std::string` or throw exceptions (all hot-path functions are `noexcept`).

All memory is acquired up front (`MemoryPool`, `OrderIndex`, `LevelLadder`, `SPSCRingBuffer`)
and resource exhaustion is reported via `RejectReason::PoolExhausted`, never by throwing.
`cpp/tests/test_alloc_guard.cpp` enforces this by replacing global `operator new/delete`
and asserting **0** allocations across 10,000 mixed operations. Do not weaken it.

## 3. Fixed-point prices only

- Prices are `lob::Price` (`int64_t` ticks); quantities are `lob::Qty` (`int64_t`).
- `double` / `float` are **banned** inside the matching engine (`cpp/include/lob`, `cpp/src`
  except `bindings.cpp`, which may convert at the Python boundary).
- Never compute `price * qty` in C++. Every addition that can overflow (level totals,
  liquidity scans) must be checked with the subtraction form `a > kMaxQty - b`.

## 4. Lock-free structures

- Shared indices are padded with `alignas` of at least `lob::kCacheLine` (64). Producer- and
  consumer-owned state is separated by `lob::kFalseSharingRange` (128) to also cover Apple
  M-series 128-byte lines and Intel adjacent-line prefetching.
- Every atomic operation names an explicit `std::memory_order_acquire`, `_release`, or
  `_relaxed`. A `seq_cst` operation requires an inline comment justifying it.
- Lock-free code must pass the ThreadSanitizer CI job (`LOB_SANITIZE=thread`).

## 5. Testing integrity

- Never weaken, delete, or skip assertions/tests to make CI pass; fix the code.
- Never mock the core matching logic. The differential fuzz test must compare the real
  `OrderBook` against the independent reference oracle in `test_differential_fuzz.cpp`.
- Every bug fix ships with a regression test (see `test_adversarial.cpp`).
- Benchmark numbers in `README.md` must be copied from real runs, never estimated.
