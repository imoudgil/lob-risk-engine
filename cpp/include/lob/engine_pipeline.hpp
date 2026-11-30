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
  // Graceful: the matching thread processes every command submitted before stop() and then
  // exits. Outbound events must keep being drained by the consumer until stop() returns.
  void stop() noexcept;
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
  alignas(kFalseSharingRange) std::atomic<std::uint64_t> processed_{0};
  std::thread thread_;
};

}  // namespace lob
