#pragma once
// Dual-thread asynchronous matching pipeline:
//
//   gateway thread --try_submit--> [SPSC inbound: OrderCommand] --> matching thread
//   gateway thread <--try_poll---- [SPSC outbound: ExecEvent]   <-- (OrderBook::execute)
//
// For every command the matching thread emits zero or more ExecType::Trade events followed by
// exactly one terminal report (Accepted / Cancelled / Modified / Rejected), in command order.
// Nothing is ever dropped: when the outbound ring is full the matching thread applies
// back-pressure (spins) until the consumer drains it.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <thread>

#include "lob/order_book.hpp"
#include "lob/platform.hpp"
#include "lob/ring_buffer.hpp"
#include "lob/types.hpp"

namespace lob {

struct PipelineConfig {
  BookConfig book{};
  std::size_t inbound_capacity{1U << 16};   // power of two
  std::size_t outbound_capacity{1U << 18};  // power of two
};

class EnginePipeline {
 public:
  explicit EnginePipeline(const PipelineConfig& config = {});
  ~EnginePipeline();
  EnginePipeline(const EnginePipeline&) = delete;
  EnginePipeline& operator=(const EnginePipeline&) = delete;
  EnginePipeline(EnginePipeline&&) = delete;
  EnginePipeline& operator=(EnginePipeline&&) = delete;

  // Spawns the matching thread (allocation happens here, never on the hot path).
  void start();
  // Graceful shutdown for a *dedicated consumer thread* setup: the matching thread processes
  // every command submitted before stop() and exits. The consumer thread must keep polling until
  // stop() returns (the matching thread never drops events, it waits for ring space).
  void stop() noexcept;

  // Graceful shutdown when the calling (gateway) thread is itself the sole consumer. Plain stop()
  // would deadlock there once the outbound ring fills: the matching thread waits for space while
  // the caller waits in join(). This keeps draining outbound events into `on_event` (on the
  // calling thread) until the matching thread has finished, then delivers the remainder.
  template <typename F>
  void stop_and_drain(F&& on_event) noexcept {
    if (!thread_.joinable()) return;
    stop_requested_.store(true, std::memory_order_release);
    ExecEvent batch[256];
    const auto drain = [&] {
      std::size_t n = 0;
      while ((n = outbound_.try_pop_batch(batch, 256)) != 0) {
        for (std::size_t i = 0; i < n; ++i) on_event(batch[i]);
      }
    };
    while (!finished_.load(std::memory_order_acquire)) {
      drain();
      cpu_relax();
    }
    thread_.join();
    drain();
  }
  [[nodiscard]] bool running() const noexcept { return thread_.joinable(); }

  // Producer (gateway) thread only.
  [[nodiscard]] bool try_submit(const OrderCommand& cmd) noexcept { return inbound_.try_push(cmd); }
  [[nodiscard]] std::size_t try_submit_batch(std::span<const OrderCommand> cmds) noexcept {
    return inbound_.try_push_batch(cmds.data(), cmds.size());
  }

  // Consumer thread only (may be the same thread as the producer).
  [[nodiscard]] bool try_poll(ExecEvent& event) noexcept { return outbound_.try_pop(event); }
  [[nodiscard]] std::size_t poll_batch(std::span<ExecEvent> out) noexcept {
    return outbound_.try_pop_batch(out.data(), out.size());
  }

  [[nodiscard]] std::uint64_t commands_processed() const noexcept {
    return processed_.load(std::memory_order_acquire);
  }
  // Only safe to inspect while the matching thread is not running.
  [[nodiscard]] const OrderBook& book() const noexcept { return book_; }

  // Builds the terminal report event for a command (shared with single-threaded references).
  [[nodiscard]] static ExecEvent make_report(const OrderCommand& cmd, const OpResult& r) noexcept;
  [[nodiscard]] static ExecEvent make_trade_event(const OrderCommand& cmd,
                                                  const Trade& t) noexcept;

 private:
  class OutboundSink;
  void run() noexcept;
  void push_blocking(const ExecEvent& event) noexcept;

  OrderBook book_;
  SPSCRingBuffer<OrderCommand> inbound_;
  SPSCRingBuffer<ExecEvent> outbound_;
  alignas(kFalseSharingRange) std::atomic<bool> stop_requested_{false};
  std::atomic<bool> abort_{false};
  std::atomic<bool> finished_{false};  // set by the matching thread as its very last action
  alignas(kFalseSharingRange) std::atomic<std::uint64_t> processed_{0};
  std::thread thread_;
};

}  // namespace lob
