// Adversarial regression tests produced by the self-audit pass. Each test pins down either a bug
// that was found and fixed, or a subtle guarantee that a plausible refactor could silently break.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <thread>
#include <vector>

#include "book_harness.hpp"
#include "lob/engine_pipeline.hpp"
#include "lob/memory_pool.hpp"
#include "lob/order_book.hpp"
#include "lob/ring_buffer.hpp"
#include "workload.hpp"

namespace lob {
namespace {

using testing::BookHarness;
using testing::small_config;

// Aborts the process if `body` has not finished within `seconds`: a deadlock regression must fail
// fast instead of hanging CI until the global timeout.
template <typename F>
void with_watchdog(int seconds, F&& body) {
  std::atomic<bool> done{false};
  std::thread dog([&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!done.load(std::memory_order_acquire)) {
      if (std::chrono::steady_clock::now() > deadline) {
        std::fprintf(stderr, "watchdog: deadlock detected\n");
        std::abort();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  body();
  done.store(true, std::memory_order_release);
  dog.join();
}

PipelineConfig tiny_outbound_pipeline() {
  PipelineConfig pc;
  pc.book.max_orders = 1U << 14;
  pc.book.max_levels = 1U << 10;
  pc.inbound_capacity = 1U << 12;
  pc.outbound_capacity = 16;  // fills almost immediately
  return pc;
}

// ---------------------------------------------------------------------------------------------
// Finding 1 (bug, fixed): EnginePipeline::stop() joined the matching thread while the caller was
// also the only consumer. With a full outbound ring the matching thread waited for space and the
// caller waited in join() -> deadlock. stop_and_drain() keeps draining while it waits.
TEST(Adversarial, StopAndDrainCannotDeadlockWhenCallerIsSoleConsumer) {
  EnginePipeline pipe(tiny_outbound_pipeline());
  testing::WorkloadGenerator gen(testing::WorkloadConfig{});
  constexpr std::size_t kCommands = 3000;
  pipe.start();
  for (std::size_t i = 0; i < kCommands; ++i) {
    const OrderCommand c = gen.next();
    while (!pipe.try_submit(c)) cpu_relax();
  }
  std::size_t reports = 0;
  std::size_t events = 0;
  std::uint64_t last_seq = 0;
  bool ordered = true;
  with_watchdog(60, [&] {
    pipe.stop_and_drain([&](const ExecEvent& e) {
      ++events;
      if (e.seq < last_seq) ordered = false;
      last_seq = e.seq;
      if (e.type != ExecType::Trade) ++reports;
    });
  });
  EXPECT_EQ(reports, kCommands) << "every command must still produce its report";
  EXPECT_GT(events, kCommands);
  EXPECT_TRUE(ordered);
  EXPECT_EQ(pipe.commands_processed(), kCommands);
  EXPECT_FALSE(pipe.running());
}

TEST(Adversarial, DestroyingARunningPipelineWithFullOutboundDoesNotHang) {
  with_watchdog(60, [] {
    EnginePipeline pipe(tiny_outbound_pipeline());
    testing::WorkloadGenerator gen(testing::WorkloadConfig{});
    pipe.start();
    for (std::size_t i = 0; i < 2000; ++i) {
      const OrderCommand c = gen.next();
      while (!pipe.try_submit(c)) cpu_relax();
    }
    // No polling, no stop(): the destructor must abort the back-pressured matching thread.
  });
  SUCCEED();
}

// ---------------------------------------------------------------------------------------------
// Finding 2 (hardening, fixed): the order-id hash was unkeyed. Ids are client-controlled, so an
// attacker could precompute ids sharing one home slot. The hash is now keyed per book; under a
// known key we deliberately build a worst-case cluster (ending on the last slot so probing wraps
// to slot 0) and verify backward-shift deletion keeps every lookup exact.
constexpr std::uint64_t kKnownSeed = 0xA5A5A5A5DEADBEEFULL;

std::vector<OrderId> colliding_ids(std::size_t count, std::size_t* slot_out = nullptr) {
  const detail::OrderIndex probe(1024, kKnownSeed);
  const std::size_t target = probe.slot_count() - 1;
  std::vector<OrderId> ids;
  for (OrderId id = 1; ids.size() < count; ++id) {
    if (probe.home_slot(id) == target) ids.push_back(id);
  }
  if (slot_out != nullptr) *slot_out = target;
  return ids;
}

TEST(Adversarial, HashFloodingClusterWithWrapAroundStaysExact) {
  const std::vector<OrderId> ids = colliding_ids(48);
  detail::OrderIndex index(1024, kKnownSeed);
  std::vector<detail::OrderNode> nodes(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) ASSERT_TRUE(index.insert(ids[i], &nodes[i]));
  std::map<OrderId, detail::OrderNode*> live;
  for (std::size_t i = 0; i < ids.size(); ++i) live[ids[i]] = &nodes[i];
  // Erase head-of-cluster, middle and tail entries, interleaved with re-inserts.
  for (const std::size_t victim : {0U, 1U, 24U, 47U, 23U, 2U, 46U}) {
    ASSERT_TRUE(index.erase(ids[victim]));
    live.erase(ids[victim]);
    for (const OrderId id : ids) {
      const auto it = live.find(id);
      ASSERT_EQ(index.find(id), it == live.end() ? nullptr : it->second) << "id " << id;
    }
  }
  ASSERT_TRUE(index.insert(ids[24], &nodes[24]));
  EXPECT_EQ(index.find(ids[24]), &nodes[24]);
  EXPECT_EQ(index.size(), live.size() + 1);

  // The same ids are harmless under any other key.
  const detail::OrderIndex other(1024, 0x0123456789ABCDEFULL);
  std::map<std::size_t, int> occupancy;
  int worst = 0;
  for (const OrderId id : ids) worst = std::max(worst, ++occupancy[other.home_slot(id)]);
  EXPECT_LE(worst, 3) << "a different key must scatter the precomputed cluster";
}

TEST(Adversarial, OrderBookWithCollidingIdsKeepsInvariants) {
  BookConfig cfg = small_config(1024, 256);
  cfg.hash_seed = kKnownSeed;
  BookHarness h(cfg);
  const std::vector<OrderId> ids = colliding_ids(40);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ASSERT_TRUE(h.buy(ids[i], 100 - static_cast<Price>(i % 5), 1 + static_cast<Qty>(i)).accepted());
  }
  for (std::size_t i = 0; i < ids.size(); i += 3) ASSERT_TRUE(h.cancel(ids[i]).accepted());
  for (std::size_t i = 1; i < ids.size(); i += 3) ASSERT_TRUE(h.modify(ids[i], 99, 1).accepted());
  const OpResult sweep = h.sell(ids.back() + 1, 1, 1'000'000, OrderType::IOC);  // not in `ids`
  EXPECT_GT(sweep.filled, 0);
  EXPECT_EQ(h.book.order_count(), 0U);
  EXPECT_TRUE(h.book.check_invariants().ok);
}

// ---------------------------------------------------------------------------------------------
// Finding 3 (fixed): size_approx() could exceed capacity for a third-thread observer. Also pins
// unsigned index wrap-around at SIZE_MAX (monotonic indices must wrap transparently).
TEST(Adversarial, SpscIndicesWrapAroundSizeMax) {
  constexpr std::size_t kStart = std::numeric_limits<std::size_t>::max() - 5;
  SPSCRingBuffer<std::uint64_t> rb(8, kStart);
  for (std::uint64_t i = 0; i < 8; ++i) ASSERT_TRUE(rb.try_push(i));
  EXPECT_FALSE(rb.try_push(99));
  EXPECT_EQ(rb.size_approx(), 8U);
  std::uint64_t out[16];
  ASSERT_EQ(rb.try_pop_batch(out, 5), 5U);
  const std::uint64_t more[5] = {8, 9, 10, 11, 12};
  ASSERT_EQ(rb.try_push_batch(more, 5), 5U);
  ASSERT_EQ(rb.try_pop_batch(out + 5, 16), 8U);
  for (std::uint64_t i = 0; i < 13; ++i) EXPECT_EQ(out[i], i);
  EXPECT_EQ(rb.size_approx(), 0U);

  // Two threads streaming across the wrap point.
  SPSCRingBuffer<std::uint64_t> ring(64, std::numeric_limits<std::size_t>::max() - 250'000);
  constexpr std::uint64_t kN = 1'000'000;
  std::atomic<std::size_t> max_seen{0};
  std::atomic<bool> stop{false};
  std::thread observer([&] {
    while (!stop.load(std::memory_order_acquire)) {
      const std::size_t s = ring.size_approx();
      if (s > max_seen.load(std::memory_order_relaxed)) max_seen.store(s, std::memory_order_relaxed);
    }
  });
  std::thread producer([&] {
    for (std::uint64_t i = 0; i < kN;) {
      if (ring.try_push(i)) {
        ++i;
      } else {
        cpu_relax();
      }
    }
  });
  std::uint64_t expect = 0;
  std::uint64_t v = 0;
  std::size_t bad = 0;
  while (expect < kN) {
    if (!ring.try_pop(v)) continue;
    if (v != expect) ++bad;
    expect = v + 1;
  }
  producer.join();
  stop.store(true, std::memory_order_release);
  observer.join();
  EXPECT_EQ(bad, 0U);
  EXPECT_LE(max_seen.load(), ring.capacity());
}

// Finding 4 (fixed): MemoryPool::owns() used `<` between unrelated pointers (unspecified).
TEST(Adversarial, MemoryPoolOwnsRejectsInteriorAndForeignPointers) {
  MemoryPool<detail::OrderNode> pool(4);
  detail::OrderNode* a = pool.allocate();
  ASSERT_NE(a, nullptr);
  EXPECT_TRUE(pool.owns(a));
  const auto* interior = reinterpret_cast<const detail::OrderNode*>(
      reinterpret_cast<const std::byte*>(a) + 8);
  EXPECT_FALSE(pool.owns(interior));
  const auto* past_end = a + 4;  // one-past-the-end of the slab
  EXPECT_FALSE(pool.owns(past_end));
  detail::OrderNode stack_node{};
  EXPECT_FALSE(pool.owns(&stack_node));
  EXPECT_FALSE(pool.owns(nullptr));
  pool.deallocate(a);
}

#if defined(LOB_ASAN_ENABLED)
TEST(AdversarialDeathTest, MemoryPoolDoubleFreeIsCaughtByAsanPoisoning) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        MemoryPool<detail::OrderNode> pool(2);
        detail::OrderNode* p = pool.allocate();
        detail::OrderNode* q = pool.allocate();  // keeps in_use() > 0 so only ASan can object
        pool.deallocate(p);
        pool.deallocate(p);
        pool.deallocate(q);
      },
      "use-after-poison");
}
#endif

// ---------------------------------------------------------------------------------------------
// Guarantee: FOK must not leak a partial fill when STP would stop the match on a deeper level.
TEST(Adversarial, FokBlockedBySelfTradeOnDeeperLevelNeverPartiallyFills) {
  BookHarness h;
  h.sell(1, 100, 10, OrderType::Limit, 1);
  h.sell(2, 101, 5, OrderType::Limit, 2);
  h.sell(3, 101, 5, OrderType::Limit, 9);  // self order for client 9, behind order 2
  h.sell(4, 101, 20, OrderType::Limit, 3);
  const auto before_asks = h.l2(Side::Sell);
  const auto before_queue = h.queue(Side::Sell, 101);
  const auto before_trades = h.book.trade_count();
  // 40 lots rest within the limit, but only 15 are reachable before the self order.
  const OpResult killed = h.buy(10, 101, 16, OrderType::FOK, 9);
  EXPECT_EQ(killed.filled, 0);
  EXPECT_EQ(killed.cancelled, 16);
  EXPECT_FALSE(killed.stp_triggered);
  EXPECT_TRUE(h.trades.empty());
  EXPECT_EQ(h.l2(Side::Sell), before_asks);
  EXPECT_EQ(h.queue(Side::Sell, 101), before_queue);
  EXPECT_EQ(h.book.trade_count(), before_trades);
  const OpResult exact = h.buy(11, 101, 15, OrderType::FOK, 9);
  EXPECT_EQ(exact.filled, 15);
  EXPECT_FALSE(exact.stp_triggered);
  EXPECT_EQ(h.queue(Side::Sell, 101), (std::vector<OrderId>{3, 4}));
}

// Guarantee: a rejected priority-losing modify must leave the order exactly where it was.
TEST(Adversarial, RejectedModifyLeavesOrderAndQueuePriorityIntact) {
  BookHarness h(small_config(/*orders=*/16, /*levels=*/2));
  h.buy(1, 100, 10);
  h.buy(2, 100, 10);
  h.sell(3, 105, 10);  // level pool now full (2 levels)
  // Re-price into a new level: needs a level, pool full, old level shared -> rejected.
  EXPECT_EQ(h.modify(1, 99, 10).reject, RejectReason::PoolExhausted);
  EXPECT_EQ(h.queue(Side::Buy, 100), (std::vector<OrderId>{1, 2}));
  EXPECT_EQ(h.leaves(1), 10);
  // Order 3 is alone on its level, so re-pricing it frees and re-uses that level: accepted.
  EXPECT_TRUE(h.modify(3, 106, 10).accepted());

  BookHarness g;
  constexpr Qty kBig = std::numeric_limits<Qty>::max();
  g.sell(1, 100, 5);
  g.sell(2, 100, kBig - 5);
  EXPECT_EQ(g.modify(1, 100, 6).reject, RejectReason::QtyOverflow);  // total would overflow
  EXPECT_EQ(g.queue(Side::Sell, 100), (std::vector<OrderId>{1, 2}));
  EXPECT_EQ(g.leaves(1), 5);
  g.sell(3, 101, kBig);
  EXPECT_EQ(g.modify(1, 101, 1).reject, RejectReason::QtyOverflow);
  EXPECT_EQ(g.queue(Side::Sell, 100), (std::vector<OrderId>{1, 2}));
}

// Guarantee: sinks observe a fully consistent book, and re-entrant mutation is refused.
class ProbingSink final : public TradeSink {
 public:
  explicit ProbingSink(OrderBook& b) : book_(b) {}
  void on_trade(const Trade& t) noexcept override {
    ++trades;
    if (!book_.check_invariants().ok) ++inconsistent;
    NullTradeSink null;
    if (book_.add_order(Order{999'999, t.price, 1, 0, 0, Side::Buy, OrderType::Limit}, null).reject ==
        RejectReason::ReentrantCall) {
      ++refused;
    }
    if (book_.cancel_order(t.maker_id).reject == RejectReason::ReentrantCall) ++refused;
    if (book_.modify_order(t.maker_id, t.price, 1, null).reject == RejectReason::ReentrantCall) {
      ++refused;
    }
  }
  int trades = 0;
  int inconsistent = 0;
  int refused = 0;

 private:
  OrderBook& book_;
};

TEST(Adversarial, TradeSinkSeesConsistentBookAndCannotReenter) {
  OrderBook book(small_config());
  NullTradeSink null;
  for (OrderId i = 1; i <= 6; ++i) {
    (void)book.add_order(Order{i, 100 + static_cast<Price>(i % 3), 4, 0, 0, Side::Sell, OrderType::Limit}, null);
  }
  ProbingSink probe(book);
  const OpResult r = book.add_order(Order{50, 102, 30, 0, 0, Side::Buy, OrderType::Limit}, probe);
  EXPECT_EQ(r.filled, 24);
  EXPECT_EQ(probe.trades, 6);
  EXPECT_EQ(probe.inconsistent, 0);
  EXPECT_EQ(probe.refused, 18);
  EXPECT_TRUE(book.add_order(Order{51, 90, 1, 0, 0, Side::Buy, OrderType::Limit}, null).accepted());
  EXPECT_TRUE(book.check_invariants().ok);
}

// Guarantee: a modify that re-prices into the same client's resting order is STP-cancelled
// (cancel-newest applies to the replacement order) and the maker is untouched.
TEST(Adversarial, ModifyIntoSelfTradeCancelsTheModifiedOrder) {
  BookHarness h;
  h.buy(1, 100, 10, OrderType::Limit, 5);
  h.sell(2, 102, 7, OrderType::Limit, 5);
  const OpResult r = h.modify(1, 103, 10);
  EXPECT_TRUE(r.accepted());
  EXPECT_TRUE(r.stp_triggered);
  EXPECT_EQ(r.cancelled, 10);
  EXPECT_FALSE(h.book.best_bid().has_value());
  EXPECT_EQ(h.leaves(2), 7);
}

// Guarantee: extreme id values and garbage Market prices are handled like any other value.
TEST(Adversarial, ExtremeIdsAndGarbageMarketPrices) {
  BookHarness h;
  constexpr OrderId kMaxId = std::numeric_limits<OrderId>::max();
  EXPECT_TRUE(h.sell(0, 100, 5).accepted());
  EXPECT_TRUE(h.sell(kMaxId, 101, 5).accepted());
  EXPECT_EQ(h.sell(kMaxId, 101, 5).reject, RejectReason::DuplicateOrderId);
  const OpResult r = h.buy(7, std::numeric_limits<Price>::min(), 8, OrderType::Market);
  EXPECT_EQ(r.filled, 8);
  ASSERT_EQ(h.trades.size(), 2U);
  EXPECT_EQ(h.trades[0].maker_id, 0U);
  EXPECT_EQ(h.trades[1].maker_id, kMaxId);
  EXPECT_EQ(h.trades[1].price, 101);
  EXPECT_TRUE(h.cancel(kMaxId).accepted());
}

}  // namespace
}  // namespace lob
