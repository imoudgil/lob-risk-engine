// Multi-threaded stress: 5,000,000 sequenced messages through the raw SPSC ring (single-item
// and batched APIs) and 5,000,000 commands through the full EnginePipeline. Verifies zero
// dropped, zero reordered and zero torn messages, and that the asynchronous pipeline produces a
// byte-for-byte identical event stream to a single-threaded reference execution.
// Set LOB_STRESS_MESSAGES to override the message count.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <thread>

#include "lob/engine_pipeline.hpp"
#include "lob/order_book.hpp"
#include "lob/ring_buffer.hpp"
#include "workload.hpp"

namespace lob {
namespace {

std::size_t message_count() {
  if (const char* env = std::getenv("LOB_STRESS_MESSAGES")) {
    const unsigned long long v = std::strtoull(env, nullptr, 10);
    if (v > 0) return static_cast<std::size_t>(v);
  }
  return 5'000'000;
}

// 32-byte message whose fields are all derived from `seq`: any torn / mixed read of a slot is
// detected because the redundant fields would no longer agree.
struct Msg {
  std::uint64_t seq;
  std::uint64_t a;
  std::uint64_t b;
  std::uint64_t c;
};
constexpr Msg make_msg(std::uint64_t s) {
  return Msg{s, s * 0x9E3779B97F4A7C15ULL, ~s, s ^ 0xDEADBEEFCAFEBABEULL};
}
constexpr bool intact(const Msg& m) {
  const Msg e = make_msg(m.seq);
  return m.a == e.a && m.b == e.b && m.c == e.c;
}

struct Verdict {
  std::size_t received = 0;
  std::size_t out_of_order = 0;
  std::size_t torn = 0;
};

void check(const Verdict& v, std::size_t n) {
  EXPECT_EQ(v.received, n) << "dropped messages";
  EXPECT_EQ(v.out_of_order, 0U) << "reordered messages";
  EXPECT_EQ(v.torn, 0U) << "torn reads";
}

TEST(SpscStress, SingleItemApiFiveMillionMessages) {
  const std::size_t n = message_count();
  SPSCRingBuffer<Msg> ring(1024);
  std::thread producer([&] {
    for (std::uint64_t s = 0; s < n;) {
      if (ring.try_push(make_msg(s))) {
        ++s;
      } else {
        cpu_relax();
      }
    }
  });
  Verdict v;
  std::uint64_t expect = 0;
  Msg m{};
  while (v.received < n) {
    if (!ring.try_pop(m)) {
      cpu_relax();
      continue;
    }
    if (m.seq != expect) ++v.out_of_order;
    if (!intact(m)) ++v.torn;
    expect = m.seq + 1;
    ++v.received;
  }
  producer.join();
  check(v, n);
  EXPECT_FALSE(ring.try_pop(m)) << "phantom message after the stream ended";
}

TEST(SpscStress, BatchApiFiveMillionMessagesWithRandomBatchSizes) {
  const std::size_t n = message_count();
  SPSCRingBuffer<Msg> ring(512);
  std::thread producer([&] {
    testing::Rng rng(1);
    Msg batch[97];
    std::uint64_t s = 0;
    while (s < n) {
      const std::size_t want = std::min<std::size_t>(1 + rng.below(97), n - s);
      for (std::size_t i = 0; i < want; ++i) batch[i] = make_msg(s + i);
      std::size_t done = 0;
      while (done < want) {
        done += ring.try_push_batch(batch + done, want - done);
        if (done < want) cpu_relax();
      }
      s += want;
    }
  });
  testing::Rng rng(2);
  Verdict v;
  std::uint64_t expect = 0;
  Msg out[61];
  while (v.received < n) {
    const std::size_t got = ring.try_pop_batch(out, 1 + rng.below(61));
    if (got == 0) {
      cpu_relax();
      continue;
    }
    for (std::size_t i = 0; i < got; ++i) {
      if (out[i].seq != expect) ++v.out_of_order;
      if (!intact(out[i])) ++v.torn;
      expect = out[i].seq + 1;
    }
    v.received += got;
  }
  producer.join();
  check(v, n);
}

// FNV-1a digest over every field of every event, in arrival order.
struct StreamDigest {
  std::uint64_t hash = 1469598103934665603ULL;
  std::size_t trades = 0;
  std::size_t reports = 0;
  void mix(std::uint64_t v) {
    hash ^= v;
    hash *= 1099511628211ULL;
  }
  void add(const ExecEvent& e) {
    mix(e.seq);
    mix(e.trade_seq);
    mix(e.order_id);
    mix(e.counter_id);
    mix(static_cast<std::uint64_t>(e.price));
    mix(static_cast<std::uint64_t>(e.qty));
    mix(static_cast<std::uint64_t>(e.leaves));
    mix(static_cast<std::uint64_t>(e.cancelled));
    mix(e.ts);
    mix(static_cast<std::uint64_t>(e.type) | static_cast<std::uint64_t>(e.reason) << 8 |
        static_cast<std::uint64_t>(e.side) << 16 | static_cast<std::uint64_t>(e.stp_triggered) << 24);
    if (e.type == ExecType::Trade) {
      ++trades;
    } else {
      ++reports;
    }
  }
};

class DigestSink final : public TradeSink {
 public:
  explicit DigestSink(StreamDigest& d) : digest_(d) {}
  void on_trade(const Trade& t) noexcept override {
    digest_.add(EnginePipeline::make_trade_event(*cmd, t));
  }
  const OrderCommand* cmd = nullptr;

 private:
  StreamDigest& digest_;
};

TEST(SpscStress, PipelineFiveMillionCommandsMatchSingleThreadedReference) {
  const std::size_t n = message_count();
  testing::WorkloadConfig wc;
  wc.seed = 77;
  PipelineConfig pc;
  pc.book.max_orders = 1U << 17;
  pc.book.max_levels = 1U << 13;
  pc.inbound_capacity = 1U << 12;
  pc.outbound_capacity = 1U << 13;

  // 1) Single-threaded reference execution of the identical command stream.
  StreamDigest expected;
  OrderBook reference(pc.book);
  {
    DigestSink sink(expected);
    testing::WorkloadGenerator gen(wc);
    for (std::size_t i = 0; i < n; ++i) {
      const OrderCommand c = gen.next();
      sink.cmd = &c;
      expected.add(EnginePipeline::make_report(c, reference.execute(c, sink)));
    }
  }

  // 2) Asynchronous run: producer thread -> matching thread -> consumer (this thread).
  EnginePipeline pipe(pc);
  pipe.start();
  std::thread producer([&] {
    testing::WorkloadGenerator gen(wc);
    OrderCommand batch[32];
    std::size_t sent = 0;
    while (sent < n) {
      const std::size_t k = std::min<std::size_t>(32, n - sent);
      for (std::size_t i = 0; i < k; ++i) batch[i] = gen.next();
      std::size_t pushed = 0;
      while (pushed < k) {
        pushed += pipe.try_submit_batch(std::span<const OrderCommand>(batch + pushed, k - pushed));
        if (pushed < k) cpu_relax();
      }
      sent += k;
    }
  });

  StreamDigest got;
  std::uint64_t expect_seq = 1;
  std::uint64_t last_trade_seq = 0;
  std::size_t seq_errors = 0;
  std::size_t trade_seq_errors = 0;
  ExecEvent events[256];
  while (got.reports < n) {
    const std::size_t k = pipe.poll_batch(events);
    if (k == 0) {
      cpu_relax();
      continue;
    }
    for (std::size_t i = 0; i < k; ++i) {
      const ExecEvent& e = events[i];
      if (e.seq != expect_seq) ++seq_errors;  // trades precede their own command's report
      if (e.type == ExecType::Trade) {
        if (e.trade_seq != last_trade_seq + 1) ++trade_seq_errors;
        last_trade_seq = e.trade_seq;
      } else {
        ++expect_seq;
      }
      got.add(e);
    }
  }
  producer.join();
  pipe.stop();
  ExecEvent extra;
  EXPECT_FALSE(pipe.try_poll(extra)) << "unexpected extra events";

  EXPECT_EQ(got.reports, n) << "dropped command reports";
  EXPECT_EQ(seq_errors, 0U) << "reordered events";
  EXPECT_EQ(trade_seq_errors, 0U) << "dropped or reordered trades";
  EXPECT_EQ(got.trades, expected.trades);
  EXPECT_EQ(got.hash, expected.hash) << "event stream differs from single-threaded reference";
  EXPECT_EQ(pipe.commands_processed(), n);
  EXPECT_GT(got.trades, n / 20);

  // Final book state must also be identical.
  EXPECT_EQ(pipe.book().order_count(), reference.order_count());
  EXPECT_EQ(pipe.book().trade_count(), reference.trade_count());
  L2Snapshot a;
  L2Snapshot b;
  pipe.book().get_l2_snapshot(kMaxL2Depth, a);
  reference.get_l2_snapshot(kMaxL2Depth, b);
  ASSERT_EQ(a.bid_depth, b.bid_depth);
  ASSERT_EQ(a.ask_depth, b.ask_depth);
  for (std::size_t i = 0; i < a.bid_depth; ++i) EXPECT_EQ(a.bids[i], b.bids[i]);
  for (std::size_t i = 0; i < a.ask_depth; ++i) EXPECT_EQ(a.asks[i], b.asks[i]);
  EXPECT_TRUE(pipe.book().check_invariants().ok);
  std::printf("[pipeline-stress] commands=%zu trades=%zu digest=%016llx\n", n, got.trades,
              static_cast<unsigned long long>(got.hash));
}

}  // namespace
}  // namespace lob
