#include "lob/engine_pipeline.hpp"

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace lob {

class EnginePipeline::OutboundSink final : public TradeSink {
 public:
  explicit OutboundSink(EnginePipeline& p) noexcept : pipeline_(p) {}
  void on_trade(const Trade& t) noexcept override {
    pipeline_.push_blocking(make_trade_event(*cmd_, t));
  }
  const OrderCommand* cmd_{nullptr};

 private:
  EnginePipeline& pipeline_;
};

EnginePipeline::EnginePipeline(const PipelineConfig& config)
    : book_(config.book),
      inbound_(config.inbound_capacity),
      outbound_(config.outbound_capacity) {}

EnginePipeline::~EnginePipeline() {
  if (thread_.joinable()) {
    // Destroyed without a graceful stop(): never hang on a full outbound ring.
    abort_.store(true, std::memory_order_relaxed);
    stop();
  }
}

void EnginePipeline::start() {
  if (thread_.joinable()) return;
  stop_requested_.store(false, std::memory_order_relaxed);
  abort_.store(false, std::memory_order_relaxed);
  finished_.store(false, std::memory_order_relaxed);
  thread_ = std::thread([this] {
#if defined(__APPLE__)
    // No hard affinity on macOS: request the latency-critical QoS class (performance cores).
    // On Linux, pin externally (taskset / cgroups) to keep the engine free of policy.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    run();
    // Release: every event pushed by run() happens-before a drainer that observes `finished_`.
    finished_.store(true, std::memory_order_release);
  });
}

void EnginePipeline::stop() noexcept {
  if (!thread_.joinable()) return;
  // Release: every command pushed by this (producer) thread before stop() is visible to the
  // matching thread once it observes the flag with acquire.
  stop_requested_.store(true, std::memory_order_release);
  thread_.join();
}

ExecEvent EnginePipeline::make_report(const OrderCommand& cmd, const OpResult& r) noexcept {
  ExecEvent e;
  e.seq = cmd.seq;
  e.order_id = cmd.id;
  e.price = cmd.price;
  e.qty = r.filled;
  e.leaves = r.resting;
  e.cancelled = r.cancelled;
  e.ts = cmd.ts;
  e.side = cmd.side;
  e.reason = r.reject;
  e.stp_triggered = r.stp_triggered;
  if (!r.accepted()) {
    e.type = ExecType::Rejected;
  } else {
    switch (cmd.type) {
      case CommandType::Add: e.type = ExecType::Accepted; break;
      case CommandType::Cancel: e.type = ExecType::Cancelled; break;
      case CommandType::Modify: e.type = ExecType::Modified; break;
    }
  }
  return e;
}

ExecEvent EnginePipeline::make_trade_event(const OrderCommand& cmd, const Trade& t) noexcept {
  ExecEvent e;
  e.seq = cmd.seq;
  e.trade_seq = t.seq;
  e.order_id = t.taker_id;
  e.counter_id = t.maker_id;
  e.price = t.price;
  e.qty = t.qty;
  e.ts = cmd.ts;
  e.type = ExecType::Trade;
  e.side = t.taker_side;
  return e;
}

void EnginePipeline::push_blocking(const ExecEvent& event) noexcept {
  while (!outbound_.try_push(event)) {
    if (abort_.load(std::memory_order_relaxed)) return;  // only during abnormal teardown
    cpu_relax();
  }
}

void EnginePipeline::run() noexcept {
  constexpr std::size_t kBatch = 64;
  OrderCommand batch[kBatch];
  OutboundSink sink(*this);
  for (;;) {
    std::size_t n = inbound_.try_pop_batch(batch, kBatch);
    if (n == 0) {
      if (stop_requested_.load(std::memory_order_acquire)) {
        // Drain anything published before the stop flag, then exit.
        n = inbound_.try_pop_batch(batch, kBatch);
        if (n == 0) break;
      } else {
        cpu_relax();
        continue;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      sink.cmd_ = &batch[i];
      const OpResult r = book_.execute(batch[i], sink);
      push_blocking(make_report(batch[i], r));
    }
    // Single writer: a plain release store avoids a locked read-modify-write.
    processed_.store(processed_.load(std::memory_order_relaxed) + n, std::memory_order_release);
    if (abort_.load(std::memory_order_relaxed)) break;
  }
}

}  // namespace lob
