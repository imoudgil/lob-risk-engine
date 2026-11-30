// Proves the hot path never touches the heap: global operator new/delete are replaced with
// counting versions, the book is warmed up, the guard is armed, and 10,000 mixed operations
// (Limit / Market / IOC / FOK / cancel / modify / STP) must perform exactly zero allocations.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#include "lob/engine_pipeline.hpp"
#include "lob/order_book.hpp"
#include "workload.hpp"

namespace alloc_guard {
thread_local bool t_armed = false;
thread_local std::size_t t_allocs = 0;
thread_local std::size_t t_frees = 0;
std::atomic<bool> g_armed{false};
std::atomic<std::size_t> g_allocs{0};
std::atomic<std::size_t> g_frees{0};

inline void note_alloc() noexcept {
  if (t_armed) ++t_allocs;
  if (g_armed.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
}
inline void note_free() noexcept {
  if (t_armed) ++t_frees;
  if (g_armed.load(std::memory_order_relaxed)) g_frees.fetch_add(1, std::memory_order_relaxed);
}
inline void* raw_alloc(std::size_t n) noexcept {
  note_alloc();
  return std::malloc(n == 0 ? 1 : n);
}
inline void* raw_aligned_alloc(std::size_t n, std::align_val_t al) noexcept {
  note_alloc();
  void* p = nullptr;
  const std::size_t a = std::max(static_cast<std::size_t>(al), sizeof(void*));
  return posix_memalign(&p, a, n == 0 ? a : n) == 0 ? p : nullptr;
}
// Kept out of line: if GCC inlines free() into a caller that obtained `p` from operator new, it
// (correctly, for ordinary code) flags -Wmismatched-new-delete; here the pairing is intentional.
[[gnu::noinline]] void raw_free(void* p) noexcept {
  if (p != nullptr) note_free();
  std::free(p);
}
void* volatile g_escape = nullptr;  // defeats new/delete elision in the self-test
}  // namespace alloc_guard

// ---- replaceable global allocation functions ([new.delete]) --------------------------------
void* operator new(std::size_t n) {
  if (void* p = alloc_guard::raw_alloc(n)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
  if (void* p = alloc_guard::raw_alloc(n)) return p;
  throw std::bad_alloc();
}
void* operator new(std::size_t n, std::align_val_t a) {
  if (void* p = alloc_guard::raw_aligned_alloc(n, a)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) {
  if (void* p = alloc_guard::raw_aligned_alloc(n, a)) return p;
  throw std::bad_alloc();
}
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return alloc_guard::raw_alloc(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  return alloc_guard::raw_alloc(n);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return alloc_guard::raw_aligned_alloc(n, a);
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
  return alloc_guard::raw_aligned_alloc(n, a);
}
void operator delete(void* p) noexcept { alloc_guard::raw_free(p); }
void operator delete[](void* p) noexcept { alloc_guard::raw_free(p); }
void operator delete(void* p, std::size_t) noexcept { alloc_guard::raw_free(p); }
void operator delete[](void* p, std::size_t) noexcept { alloc_guard::raw_free(p); }
void operator delete(void* p, std::align_val_t) noexcept { alloc_guard::raw_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { alloc_guard::raw_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { alloc_guard::raw_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  alloc_guard::raw_free(p);
}
void operator delete(void* p, const std::nothrow_t&) noexcept { alloc_guard::raw_free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { alloc_guard::raw_free(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept {
  alloc_guard::raw_free(p);
}
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept {
  alloc_guard::raw_free(p);
}

namespace lob {
namespace {

void arm() {
  alloc_guard::t_allocs = 0;
  alloc_guard::t_frees = 0;
  alloc_guard::t_armed = true;
}
void disarm() { alloc_guard::t_armed = false; }

struct Tally {
  std::size_t limit = 0, market = 0, ioc = 0, fok_killed = 0, fok_filled = 0, cancels = 0,
              modifies = 0, trades = 0, stp = 0, rejects = 0;
};

void tally(Tally& t, const OrderCommand& c, const OpResult& r) noexcept {
  t.trades += r.trades;
  if (r.stp_triggered) ++t.stp;
  if (!r.accepted()) {
    ++t.rejects;
    return;
  }
  switch (c.type) {
    case CommandType::Cancel: ++t.cancels; return;
    case CommandType::Modify: ++t.modifies; return;
    case CommandType::Add: break;
  }
  switch (c.order_type) {
    case OrderType::Limit: ++t.limit; break;
    case OrderType::Market: ++t.market; break;
    case OrderType::IOC: ++t.ioc; break;
    case OrderType::FOK: ++(r.filled > 0 ? t.fok_filled : t.fok_killed); break;
  }
}

TEST(AllocGuard, GuardDetectsHeapAllocations) {
  // Self-test: if the replacement were not linked in, the zero-allocation tests would pass
  // vacuously. Make sure a real allocation is observed.
  arm();
  int* p = new int(7);
  alloc_guard::g_escape = p;
  delete p;
  std::vector<int> v(64, 1);
  alloc_guard::g_escape = v.data();
  disarm();
  v.clear();
  v.shrink_to_fit();
  EXPECT_GE(alloc_guard::t_allocs, 2U);
  EXPECT_GE(alloc_guard::t_frees, 1U);
}

TEST(AllocGuard, TenThousandMixedBookOperationsPerformZeroAllocations) {
  BookConfig cfg;
  cfg.max_orders = 1U << 16;
  cfg.max_levels = 1U << 12;
  OrderBook book(cfg);
  TradeBuffer trades(1U << 16);
  testing::WorkloadConfig wc;
  wc.seed = 2024;
  wc.live_window = 4096;
  wc.clients = 6;  // few clients => frequent self-trade-prevention events
  testing::WorkloadGenerator gen(wc);
  std::vector<OrderCommand> warmup(50'000);
  std::vector<OrderCommand> measured(10'000);
  gen.fill(warmup);
  gen.fill(measured);
  for (const OrderCommand& c : warmup) {
    (void)book.execute(c, trades);
    trades.clear();
  }

  Tally t;
  L2Snapshot snap;
  Price checksum = 0;
  arm();
  for (const OrderCommand& c : measured) {
    const OpResult r = book.execute(c, trades);
    tally(t, c, r);
    book.get_l2_snapshot(10, snap);
    checksum += book.best_bid().value_or(0) + book.best_ask().value_or(0) +
                book.spread().value_or(0) + book.mid_price().value_or(0);
    trades.clear();
  }
  disarm();

  EXPECT_EQ(alloc_guard::t_allocs, 0U) << "operator new called on the hot path";
  EXPECT_EQ(alloc_guard::t_frees, 0U) << "operator delete called on the hot path";
  EXPECT_NE(checksum, 0);
  EXPECT_TRUE(book.check_invariants().ok);
  // The measured window must genuinely cover every operation class.
  EXPECT_GT(t.limit, 0U);
  EXPECT_GT(t.market, 0U);
  EXPECT_GT(t.ioc, 0U);
  EXPECT_GT(t.fok_killed, 0U);
  EXPECT_GT(t.fok_filled, 0U);
  EXPECT_GT(t.cancels, 0U);
  EXPECT_GT(t.modifies, 0U);
  EXPECT_GT(t.trades, 0U);
  EXPECT_GT(t.stp, 0U);
  EXPECT_GT(t.rejects, 0U);
  std::printf("[alloc-guard] limit=%zu market=%zu ioc=%zu fok(kill/fill)=%zu/%zu cancel=%zu "
              "modify=%zu trades=%zu stp=%zu rejects=%zu allocs=%zu\n",
              t.limit, t.market, t.ioc, t.fok_killed, t.fok_filled, t.cancels, t.modifies,
              t.trades, t.stp, t.rejects, alloc_guard::t_allocs);
}

TEST(AllocGuard, PoolExhaustionPathPerformsZeroAllocations) {
  BookConfig cfg;
  cfg.max_orders = 8;
  cfg.max_levels = 4;
  OrderBook book(cfg);
  NullTradeSink sink;
  std::size_t exhausted = 0;
  arm();
  for (OrderId id = 1; id <= 10'000; ++id) {
    const Side s = (id & 1U) != 0 ? Side::Buy : Side::Sell;
    const Price px = s == Side::Buy ? 100 - static_cast<Price>(id % 6) : 101 + static_cast<Price>(id % 6);
    const OpResult r = book.add_order(Order{id, px, 1, 0, 0, s, OrderType::Limit}, sink);
    if (r.reject == RejectReason::PoolExhausted) {
      ++exhausted;
      (void)book.cancel_order(id - 1);
      (void)book.cancel_order(id - 2);
    }
  }
  disarm();
  EXPECT_EQ(alloc_guard::t_allocs, 0U);
  EXPECT_GT(exhausted, 0U);
}

TEST(AllocGuard, PipelineSteadyStateIsAllocationFreeOnBothThreads) {
  PipelineConfig pc;
  pc.book.max_orders = 1U << 16;
  pc.book.max_levels = 1U << 12;
  pc.inbound_capacity = 1U << 12;
  pc.outbound_capacity = 1U << 14;
  EnginePipeline pipe(pc);
  testing::WorkloadGenerator gen(testing::WorkloadConfig{});
  std::vector<OrderCommand> cmds(40'000);
  gen.fill(cmds);
  ExecEvent ev;
  std::size_t reports = 0;
  const auto pump = [&](std::size_t begin, std::size_t end) {
    std::size_t next = begin;
    while (reports < end) {
      if (next < end && pipe.try_submit(cmds[next])) ++next;
      while (pipe.try_poll(ev)) {
        if (ev.type != ExecType::Trade) ++reports;
      }
    }
  };
  pipe.start();
  pump(0, 20'000);  // warm-up (thread start-up, page faults)
  alloc_guard::g_allocs.store(0, std::memory_order_relaxed);
  // Arming is ordered before every later command by the inbound ring's release/acquire pair,
  // so the matching thread is guaranteed to observe the flag while processing them.
  alloc_guard::g_armed.store(true, std::memory_order_release);
  pump(20'000, cmds.size());
  alloc_guard::g_armed.store(false, std::memory_order_release);
  pipe.stop();
  EXPECT_EQ(alloc_guard::g_allocs.load(std::memory_order_acquire), 0U)
      << "allocation on producer or matching thread";
  EXPECT_EQ(reports, cmds.size());
  EXPECT_EQ(pipe.commands_processed(), cmds.size());
}

}  // namespace
}  // namespace lob
