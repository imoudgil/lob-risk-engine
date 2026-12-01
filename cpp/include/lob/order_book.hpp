#pragma once
// Price-time priority limit order book with zero heap allocation on every mutating path.
//
// Data structures (all sized once at construction):
//   * MemoryPool<OrderNode>  — 64-byte order nodes, one cache line each.
//   * MemoryPool<PriceLevel> — price levels holding an intrusive doubly-linked FIFO of nodes.
//   * OrderIndex             — open-addressed (linear probing, backward-shift delete) id -> node.
//   * LevelLadder (per side) — contiguous price array sorted worst..best, best at the back, so
//                              top-of-book access, insertion near the touch and removal of the
//                              best level are O(1) amortised memmoves of a few bytes.
//
// Complexity: add O(log L + fills), cancel O(1) unlink (+ O(k) memmove when a level empties,
// k = number of better levels), modify-down O(1), best bid/ask O(1), L2 top-N O(N).

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "lob/memory_pool.hpp"
#include "lob/platform.hpp"
#include "lob/types.hpp"

namespace lob {

// ------------------------------------------------------------------------------------------
// Trade output. Sinks are invoked synchronously from inside the matching loop; they must not
// allocate on the hot path and must not call back into the same OrderBook (rejected with
// RejectReason::ReentrantCall).
class TradeSink {
 public:
  TradeSink() = default;
  TradeSink(const TradeSink&) = default;
  TradeSink& operator=(const TradeSink&) = default;
  virtual ~TradeSink() = default;
  virtual void on_trade(const Trade& trade) noexcept = 0;
};

class NullTradeSink final : public TradeSink {
 public:
  void on_trade(const Trade&) noexcept override {}
};

// Fixed-capacity trade buffer: storage allocated once, overflow counted (never reallocates).
class TradeBuffer final : public TradeSink {
 public:
  explicit TradeBuffer(std::size_t capacity)
      : data_(std::make_unique<Trade[]>(capacity)), capacity_(capacity) {}
  void on_trade(const Trade& trade) noexcept override {
    if (LOB_LIKELY(size_ < capacity_)) {
      data_[size_++] = trade;
    } else {
      ++dropped_;
    }
  }
  [[nodiscard]] std::span<const Trade> trades() const noexcept { return {data_.get(), size_}; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t dropped() const noexcept { return dropped_; }
  void clear() noexcept {
    size_ = 0;
    dropped_ = 0;
  }

 private:
  std::unique_ptr<Trade[]> data_;
  std::size_t capacity_;
  std::size_t size_{0};
  std::size_t dropped_{0};
};

// Adapts any callable `void(const Trade&) noexcept` without type erasure allocation.
template <typename F>
class CallbackTradeSink final : public TradeSink {
 public:
  explicit CallbackTradeSink(F f) : f_(std::move(f)) {}
  void on_trade(const Trade& trade) noexcept override { f_(trade); }

 private:
  F f_;
};

// ------------------------------------------------------------------------------------------
namespace detail {

struct PriceLevel;

struct alignas(kCacheLine) OrderNode {
  OrderId id;
  Price price;
  Qty qty;  // remaining
  Timestamp ts;
  OrderNode* prev;
  OrderNode* next;
  PriceLevel* level;
  ClientId client;
  Side side;
};
static_assert(sizeof(OrderNode) == kCacheLine, "one order node per cache line");

struct alignas(kCacheLine) PriceLevel {
  Price price;
  Qty total_qty;
  OrderNode* head;  // oldest (highest priority)
  OrderNode* tail;  // newest
  std::uint32_t count;
  Side side;
};
static_assert(sizeof(PriceLevel) == kCacheLine);

// Open-addressed OrderId -> OrderNode* map. Capacity is a power of two >= 2x max entries so
// the load factor never exceeds 0.5; deletion uses backward shifting (no tombstones), so probe
// lengths stay bounded under unlimited add/cancel churn.
//
// The hash is keyed with a per-book secret seed: OrderIds are client-controlled, so an unkeyed
// hash would let an adversary precompute ids that all share one home slot (hash flooding).
class OrderIndex {
 public:
  explicit OrderIndex(std::size_t max_entries, std::uint64_t seed = 0x2545F4914F6CDD1DULL);
  [[nodiscard]] OrderNode* find(OrderId id) const noexcept;
  [[nodiscard]] bool insert(OrderId id, OrderNode* node) noexcept;  // false: duplicate or full
  bool erase(OrderId id) noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::size_t slot_count() const noexcept { return mask_ + 1; }
  [[nodiscard]] std::size_t home_slot(OrderId id) const noexcept;

 private:
  struct Slot {
    OrderId key;
    OrderNode* node;  // nullptr == empty
  };
  std::unique_ptr<Slot[]> slots_;
  std::size_t mask_;
  std::size_t max_entries_;
  std::size_t size_{0};
  std::uint64_t seed_;
};

// One side of the book: parallel arrays (prices for cache-friendly search, level pointers)
// sorted from the worst price at index 0 to the best price at index size-1.
class LevelLadder {
 public:
  LevelLadder(Side side, std::size_t capacity);
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] PriceLevel* best() const noexcept {
    return size_ != 0 ? levels_[size_ - 1] : nullptr;
  }
  // rank 0 == best level
  [[nodiscard]] PriceLevel* at_rank(std::size_t rank) const noexcept {
    return levels_[size_ - 1 - rank];
  }
  [[nodiscard]] Price price_at_index(std::size_t i) const noexcept { return prices_[i]; }
  [[nodiscard]] PriceLevel* level_at_index(std::size_t i) const noexcept { return levels_[i]; }
  [[nodiscard]] PriceLevel* find(Price price) const noexcept;
  [[nodiscard]] bool insert(PriceLevel* level) noexcept;  // false when full
  void erase(const PriceLevel* level) noexcept;
  void pop_best() noexcept { --size_; }
  // true if `a` is strictly worse than `b` for this side
  [[nodiscard]] bool worse(Price a, Price b) const noexcept {
    return side_ == Side::Buy ? a < b : a > b;
  }

 private:
  [[nodiscard]] std::size_t lower_index(Price price) const noexcept;
  Side side_;
  std::size_t size_{0};
  std::size_t capacity_;
  std::unique_ptr<Price[]> prices_;
  std::unique_ptr<PriceLevel*[]> levels_;
};

}  // namespace detail

// ------------------------------------------------------------------------------------------
struct BookConfig {
  std::size_t max_orders{1U << 20};  // maximum simultaneously resting orders
  std::size_t max_levels{1U << 16};  // maximum simultaneously populated price levels (both sides)
  bool self_trade_prevention{true};  // cancel-newest when maker/taker share a non-zero ClientId
  // Secret key for the order-id hash. 0 = draw from std::random_device at construction (default,
  // defeats precomputed collisions); any other value gives a reproducible layout. Matching results
  // never depend on it.
  std::uint64_t hash_seed{0};
};

inline constexpr std::size_t kMaxL2Depth = 64;

struct L2Snapshot {
  std::array<L2Level, kMaxL2Depth> bids{};
  std::array<L2Level, kMaxL2Depth> asks{};
  std::size_t bid_depth{0};
  std::size_t ask_depth{0};
};

struct InvariantReport {
  bool ok{true};
  const char* what{"ok"};
};

class OrderBook {
 public:
  explicit OrderBook(const BookConfig& config = {});
  OrderBook(const OrderBook&) = delete;
  OrderBook& operator=(const OrderBook&) = delete;
  OrderBook(OrderBook&&) = delete;
  OrderBook& operator=(OrderBook&&) = delete;
  ~OrderBook() = default;

  // ---- hot path (noexcept, zero allocation) ---------------------------------------------
  OpResult add_order(const Order& order, TradeSink& sink) noexcept;
  OpResult cancel_order(OrderId id) noexcept;
  // Same price and qty <= leaves: in-place reduction, FIFO priority kept.
  // Price change or qty increase: order is pulled and re-entered as a new Limit order (loses
  // priority, may trade immediately). `ts` == 0 keeps the original timestamp.
  OpResult modify_order(OrderId id, Price new_price, Qty new_qty, TradeSink& sink,
                        Timestamp ts = 0) noexcept;
  OpResult execute(const OrderCommand& cmd, TradeSink& sink) noexcept;

  // ---- market data ------------------------------------------------------------------------
  [[nodiscard]] std::optional<Price> best_bid() const noexcept;
  [[nodiscard]] std::optional<Price> best_ask() const noexcept;
  [[nodiscard]] std::optional<Price> spread() const noexcept;     // ask - bid (ticks)
  [[nodiscard]] std::optional<Price> mid_price() const noexcept;  // floor((bid + ask) / 2)
  std::size_t get_l2_side(Side side, std::span<L2Level> out) const noexcept;
  void get_l2_snapshot(std::size_t depth, L2Snapshot& out) const noexcept;

  // ---- introspection ----------------------------------------------------------------------
  [[nodiscard]] bool get_order(OrderId id, Order& out) const noexcept;
  // Writes the FIFO queue of order ids at `price` on `side`; returns the number of orders at
  // the level (may exceed out.size()).
  std::size_t level_queue(Side side, Price price, std::span<OrderId> out) const noexcept;
  [[nodiscard]] std::size_t order_count() const noexcept { return order_pool_.in_use(); }
  [[nodiscard]] std::size_t level_count(Side side) const noexcept { return ladder(side).size(); }
  [[nodiscard]] std::size_t level_count() const noexcept { return level_pool_.in_use(); }
  [[nodiscard]] std::uint64_t trade_count() const noexcept { return trade_seq_; }
  [[nodiscard]] const BookConfig& config() const noexcept { return config_; }
  // Full structural validation (O(n)); intended for tests and debugging, not the hot path.
  [[nodiscard]] InvariantReport check_invariants() const noexcept;

 private:
  [[nodiscard]] detail::LevelLadder& ladder(Side s) noexcept {
    return s == Side::Buy ? bids_ : asks_;
  }
  [[nodiscard]] const detail::LevelLadder& ladder(Side s) const noexcept {
    return s == Side::Buy ? bids_ : asks_;
  }
  OpResult add_unchecked(const Order& order, TradeSink& sink) noexcept;
  [[nodiscard]] RejectReason check_rest_capacity(Side side, Price price, Qty qty) const noexcept;
  [[nodiscard]] bool can_fill_fully(const Order& taker) const noexcept;
  Qty match(const Order& taker, TradeSink& sink, OpResult& result) noexcept;
  void rest(const Order& order, Qty qty) noexcept;
  void remove_resting(detail::OrderNode* node) noexcept;
  [[nodiscard]] bool stp_applies(ClientId taker_client) const noexcept {
    return config_.self_trade_prevention && taker_client != kAnonymousClient;
  }

  BookConfig config_;
  MemoryPool<detail::OrderNode> order_pool_;
  MemoryPool<detail::PriceLevel> level_pool_;
  detail::OrderIndex index_;
  detail::LevelLadder bids_;
  detail::LevelLadder asks_;
  std::uint64_t trade_seq_{0};
  bool in_dispatch_{false};  // true while a TradeSink callback is running
};

}  // namespace lob
